import json
import time
from typing import Literal

from payguard.agents.llm_client import LLMClient, LocalCalibratedReasoner
from payguard.agents.tools import ToolRegistry
from payguard.config import Settings
from payguard.safety.guardrails import inspect_and_sanitize
from payguard.schemas import (
    EvidenceBundle,
    RiskCategory,
    RiskDecision,
    TransactionRecord,
    TriageResult,
    Verdict,
)

RetrievalMode = Literal["baseline", "vector_rag", "graph_rag"]

DECISION_SYSTEM_PROMPT = (
    "You are a payment risk investigator. Analyze the provided SQL features, "
    "entity-graph signals, and retrieved policies. Return strict JSON with keys: "
    "risk_score (float 0..1), category, rationale, cited_evidence (list of doc_ids)."
)


class RiskInvestigationOrchestrator:
    """Multi-agent pipeline: Triage -> SQL/Graph Investigator -> Policy RAG -> Decision."""

    def __init__(
        self,
        tools: ToolRegistry,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.tools = tools
        self.settings = settings or Settings()
        self.llm: LLMClient = llm or LocalCalibratedReasoner()

    def triage(self, tx: TransactionRecord) -> TriageResult:
        if tx.amount < 15.0:
            suspected = RiskCategory.CARD_TESTING
            priority = "high"
        elif tx.amount >= 800.0 and tx.dispute_text:
            suspected = RiskCategory.SELLER_BUST_OUT
            priority = "high"
        elif tx.amount >= 500.0:
            suspected = RiskCategory.ACCOUNT_TAKEOVER
            priority = "medium"
        else:
            suspected = RiskCategory.LEGITIMATE
            priority = "normal"

        return TriageResult(
            tx_id=tx.tx_id,
            suspected_category=suspected,
            priority=priority,
            requires_graph_lookup=True,
        )

    def investigate(
        self,
        tx: TransactionRecord,
        mode: RetrievalMode = "graph_rag",
    ) -> RiskDecision:
        t0 = time.perf_counter()
        triage_res = self.triage(tx)
        sanitized = inspect_and_sanitize(tx.dispute_text)

        evidence = EvidenceBundle(
            injection_detected=sanitized.injection_detected,
            pii_redacted_count=sanitized.pii_redacted_count,
        )

        evidence.tool_calls_attempted += 1
        sql_features = self.tools.query_sql_features(tx.tx_id)
        evidence.sql_features = sql_features
        evidence.tool_calls_succeeded += 1

        if mode == "graph_rag" and triage_res.requires_graph_lookup:
            evidence.tool_calls_attempted += 1
            evidence.graph_signals = self.tools.query_graph_signals(tx)
            evidence.tool_calls_succeeded += 1

        if mode in ("vector_rag", "graph_rag"):
            evidence.tool_calls_attempted += 1
            query = f"{triage_res.suspected_category.value} {tx.merchant_category} {sanitized.text}"
            graph_ctx = evidence.graph_signals if mode == "graph_rag" else None
            evidence.retrieved_policies = self.tools.retrieve_policies(query, graph_signals=graph_ctx)
            evidence.tool_calls_succeeded += 1

        payload = {
            "tx_id": tx.tx_id,
            "triage_priority": triage_res.priority,
            "merchant_category": tx.merchant_category,
            "region": tx.region,
            "sanitized_dispute": sanitized.text,
            "injection_detected": sanitized.injection_detected,
            "sql_features": evidence.sql_features,
            "graph_signals": evidence.graph_signals,
            "retrieved_policies": evidence.retrieved_policies,
        }

        llm_resp = self.llm.complete(DECISION_SYSTEM_PROMPT, json.dumps(payload))
        parsed = json.loads(llm_resp.content)
        risk_score = float(parsed.get("risk_score", 0.5))
        verdict = self._score_to_verdict(risk_score)

        raw_cat = parsed.get("category", triage_res.suspected_category.value)
        try:
            category = RiskCategory(raw_cat)
        except ValueError:
            category = triage_res.suspected_category

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return RiskDecision(
            tx_id=tx.tx_id,
            risk_score=risk_score,
            verdict=verdict,
            category=category,
            rationale=str(parsed.get("rationale", "")),
            cited_evidence=list(parsed.get("cited_evidence", [])),
            latency_ms=elapsed_ms,
            estimated_cost_usd=llm_resp.estimated_cost_usd,
            evidence=evidence,
        )

    def _score_to_verdict(self, score: float) -> Verdict:
        if score >= self.settings.high_risk_threshold:
            return Verdict.ESCALATE
        if score >= self.settings.review_threshold:
            return Verdict.HOLD
        return Verdict.APPROVE
