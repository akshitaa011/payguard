import json
from pathlib import Path
from typing import Any

from payguard.agents.orchestrator import RetrievalMode, RiskInvestigationOrchestrator
from payguard.agents.tools import ToolRegistry
from payguard.config import Settings
from payguard.data.generator import generate_synthetic_dataset
from payguard.data.store import TransactionStore
from payguard.eval.metrics import evaluate_predictions
from payguard.graph.entity_graph import EntityGraph
from payguard.graph.graph_rag import GraphRAGRetriever


def run_ablation_benchmark(
    n_transactions: int = 400,
    settings: Settings | None = None,
    save_report: bool = True,
) -> dict[str, Any]:
    cfg = settings or Settings()
    records, policies = generate_synthetic_dataset(n_transactions=n_transactions, seed=cfg.seed)

    store = TransactionStore(":memory:")
    store.load_transactions(records)
    store.load_policies(policies)

    graph = EntityGraph.from_transactions(records)
    retriever = GraphRAGRetriever(policies)
    tools = ToolRegistry(
        store=store,
        graph=graph,
        retriever=retriever,
        max_hops=cfg.max_graph_hops,
        top_k_policies=cfg.top_k_policies,
    )
    orchestrator = RiskInvestigationOrchestrator(tools=tools, settings=cfg)

    eval_slice = records[int(len(records) * 0.5) :]
    modes: tuple[RetrievalMode, ...] = ("baseline", "vector_rag", "graph_rag")
    results: dict[str, Any] = {}

    for mode in modes:
        decisions = [orchestrator.investigate(tx, mode=mode) for tx in eval_slice]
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
