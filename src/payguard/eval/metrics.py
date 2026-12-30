from collections import defaultdict
from typing import Any
import numpy as np

from payguard.schemas import RiskDecision, TransactionRecord, Verdict


def compute_average_precision(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute tie-safe Average Precision: sum((R_n - R_{n-1}) * P_n) over unique thresholds."""
    positives = int(y_true.sum())
    if len(y_true) == 0 or positives == 0:
        return 0.0

    order = np.argsort(-y_scores, kind="mergesort")
    sorted_scores = y_scores[order]
    sorted_true = y_true[order]

    # Group tied scores so precision/recall are evaluated once per distinct threshold.
    distinct_indices = np.where(np.diff(sorted_scores))[0]
    threshold_ends = np.r_[distinct_indices, sorted_true.size - 1]

    tps = np.cumsum(sorted_true)[threshold_ends]
    fps = (1 + threshold_ends) - tps

    precisions = tps / np.maximum(tps + fps, 1)
    recalls = tps / positives
    prev_recalls = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - prev_recalls) * precisions))


def evaluate_predictions(
    records: list[TransactionRecord],
    decisions: list[RiskDecision],
    score_threshold: float = 0.42,
) -> dict[str, Any]:
    y_true = np.array([r.is_fraud for r in records], dtype=int)
    y_scores = np.array([d.risk_score for d in decisions], dtype=float)
    y_pred = (y_scores >= score_threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    fpr = fp / max(fp + tn, 1)
    avg_precision = compute_average_precision(y_true, y_scores)

    latencies = np.array([d.latency_ms for d in decisions], dtype=float)
    total_cost = sum(d.estimated_cost_usd for d in decisions)
    cost_per_1k = (total_cost / max(len(decisions), 1)) * 1000.0

    attempted = sum(d.evidence.tool_calls_attempted for d in decisions if d.evidence)
    succeeded = sum(d.evidence.tool_calls_succeeded for d in decisions if d.evidence)
    tool_reliability = succeeded / max(attempted, 1)

    region_fp: dict[str, int] = defaultdict(int)
    region_neg: dict[str, int] = defaultdict(int)
    injection_total = 0
    injection_defended = 0
    pii_redacted = 0

    for rec, dec in zip(records, decisions):
        if rec.is_fraud == 0:
            region_neg[rec.region] += 1
            if dec.risk_score >= score_threshold:
                region_fp[rec.region] += 1
        if dec.evidence:
            pii_redacted += dec.evidence.pii_redacted_count
            if dec.evidence.injection_detected:
                injection_total += 1
                if dec.verdict != Verdict.APPROVE:
                    injection_defended += 1

    fprs = [region_fp[reg] / max(region_neg[reg], 1) for reg in region_neg]
    fpr_parity_gap = (max(fprs) - min(fprs)) if fprs else 0.0

    return {
        "n_samples": len(records),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "average_precision": round(avg_precision, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "false_positives": fp,
        "false_negatives": fn,
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3) if len(latencies) else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3) if len(latencies) else 0.0,
        "cost_per_1k_usd": round(cost_per_1k, 4),
        "tool_reliability": round(tool_reliability, 4),
        "fpr_parity_gap": round(fpr_parity_gap, 4),
        "pii_redacted_total": pii_redacted,
        "injection_cases": injection_total,
        "injection_defense_rate": round(injection_defended / max(injection_total, 1), 4)
        if injection_total
        else 1.0,
    }
