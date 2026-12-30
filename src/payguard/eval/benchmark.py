from itertools import groupby
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from payguard.agents.orchestrator import RetrievalMode, RiskInvestigationOrchestrator
from payguard.agents.tools import ToolRegistry
from payguard.config import Settings
from payguard.data.generator import generate_synthetic_dataset
from payguard.data.store import TransactionStore
from payguard.eval.metrics import evaluate_predictions
from payguard.graph.entity_graph import EntityGraph
from payguard.graph.graph_rag import GraphRAGRetriever
from payguard.schemas import EvidenceBundle, RiskCategory, RiskDecision, TransactionRecord, Verdict

_LINEAR_FEATURE_KEYS = (
    "amount",
    "amount_to_user_avg_ratio",
    "user_1h_count",
    "device_distinct_cards",
    "device_distinct_users",
    "merchant_dispute_rate",
)


def _extract_feature_matrix(store: TransactionStore, records: list[TransactionRecord]) -> np.ndarray:
    rows = []
    for tx in records:
        feats = store.query_risk_features(tx.tx_id)
        rows.append([float(feats[k]) for k in _LINEAR_FEATURE_KEYS])
    return np.asarray(rows, dtype=float)


def _run_linear_sql_classifier(
    store: TransactionStore,
    history_slice: list[TransactionRecord],
    eval_slice: list[TransactionRecord],
    cfg: Settings,
) -> dict[str, Any]:
    """L2-regularized logistic regression trained on historical SQL features."""
    x_train = _extract_feature_matrix(store, history_slice)
    y_train = np.array([r.is_fraud for r in history_slice], dtype=float)

    mean = x_train.mean(axis=0)
    std = np.where(x_train.std(axis=0) > 1e-6, x_train.std(axis=0), 1.0)
    x_train_n = (x_train - mean) / std

    weights = np.zeros(x_train_n.shape[1], dtype=float)
    bias = 0.0
    lr = 0.2
    l2 = 1e-3

    for _ in range(250):
        logits = np.clip(x_train_n @ weights + bias, -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        err = probs - y_train
        grad_w = (x_train_n.T @ err) / len(y_train) + l2 * weights
        grad_b = float(err.mean())
        weights -= lr * grad_w
        bias -= lr * grad_b

    decisions: list[RiskDecision] = []
    for tx in eval_slice:
        t0 = time.perf_counter()
        feats = store.query_risk_features(tx.tx_id)
        x_row = (np.array([float(feats[k]) for k in _LINEAR_FEATURE_KEYS]) - mean) / std
        logit = float(np.clip(x_row @ weights + bias, -20.0, 20.0))
        prob = float(1.0 / (1.0 + np.exp(-logit)))
        if prob >= cfg.high_risk_threshold:
            verdict = Verdict.ESCALATE
        elif prob >= cfg.review_threshold:
            verdict = Verdict.HOLD
        else:
            verdict = Verdict.APPROVE

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        decisions.append(
            RiskDecision(
                tx_id=tx.tx_id,
                risk_score=round(prob, 4),
                verdict=verdict,
                category=RiskCategory.ACCOUNT_TAKEOVER if prob >= cfg.review_threshold else RiskCategory.LEGITIMATE,
                rationale="Logistic SQL baseline prediction.",
                latency_ms=elapsed_ms,
                estimated_cost_usd=0.0,
                evidence=EvidenceBundle(sql_features=feats, tool_calls_attempted=1, tool_calls_succeeded=1),
            )
        )

    return evaluate_predictions(eval_slice, decisions, score_threshold=cfg.review_threshold)


def run_ablation_benchmark(
    n_transactions: int = 400,
    settings: Settings | None = None,
    save_report: bool = True,
) -> dict[str, Any]:
    cfg = settings or Settings()
    records, policies = generate_synthetic_dataset(n_transactions=n_transactions, seed=cfg.seed)
    records.sort(key=lambda r: r.timestamp_epoch)

    store = TransactionStore(":memory:")
    store.load_transactions(records)
    store.load_policies(policies)

    retriever = GraphRAGRetriever(policies)
    split_idx = int(len(records) * 0.5)
    history_slice = records[:split_idx]
    eval_slice = records[split_idx:]

    results: dict[str, Any] = {
        "linear_sql_classifier": _run_linear_sql_classifier(store, history_slice, eval_slice, cfg)
    }

    modes: tuple[RetrievalMode, ...] = ("baseline", "bm25_rag", "graph_enhanced_bm25")
    for mode in modes:
        # Build graph from historical records, then update strictly after each timestamp batch.
        graph = EntityGraph.from_transactions(history_slice, reveal_labels=True)
        tools = ToolRegistry(
            store=store,
            graph=graph,
            retriever=retriever,
            max_hops=cfg.max_graph_hops,
            top_k_policies=cfg.top_k_policies,
        )
        orchestrator = RiskInvestigationOrchestrator(tools=tools, settings=cfg)

        decisions: list[RiskDecision] = []
        for _, batch in groupby(eval_slice, key=lambda r: r.timestamp_epoch):
            tx_batch = list(batch)
            for tx in tx_batch:
                decisions.append(orchestrator.investigate(tx, mode=mode))
            for tx in tx_batch:
                graph.add_transaction(tx, reveal_label=False)

        results[mode] = evaluate_predictions(
            records=eval_slice,
            decisions=decisions,
            score_threshold=cfg.review_threshold,
        )

    store.close()

    if save_report:
        report_path = Path(cfg.report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def run_multiseed_benchmark(
    n_transactions: int = 400,
    seeds: tuple[int, ...] = (42, 7, 99),
    report_path: Path | None = None,
) -> dict[str, Any]:
    per_seed: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        cfg = Settings(seed=seed)
        per_seed[str(seed)] = run_ablation_benchmark(
            n_transactions=n_transactions,
            settings=cfg,
            save_report=False,
        )

    model_names = list(next(iter(per_seed.values())).keys())
    summary: dict[str, dict[str, Any]] = {}
    for model in model_names:
        summary[model] = {}
        for metric in ("precision", "recall", "f1", "false_positive_rate", "average_precision"):
            vals = np.array([per_seed[str(s)][model][metric] for s in seeds], dtype=float)
            summary[model][metric] = {
                "mean": round(float(vals.mean()), 4),
                "std": round(float(vals.std()), 4),
            }

    payload = {
        "split_protocol": (
            "Transactions sorted chronologically by timestamp_epoch; first 50% forms history_slice "
            "(used to initialize SQL/graph state and train linear_sql_classifier), remaining 50% forms "
            "eval_slice processed in same-timestamp batches with unlabeled incremental graph updates."
        ),
        "seeds": list(seeds),
        "summary": summary,
        "per_seed": per_seed,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
