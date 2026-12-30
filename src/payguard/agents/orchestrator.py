import json
import math
import time
import urllib.error
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from payguard.agents.llm_client import (
    LLMClient,
    OpenAICompatibleClient,
    RuleBasedBaselineReasoner,
)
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

RetrievalMode = Literal["baseline", "bm25_rag", "graph_enhanced_bm25"]

DECISION_SYSTEM_PROMPT = (
    "You are a payment risk investigator. Analyze the provided SQL features, "
    "entity-graph signals, and retrieved policies. Return strict JSON with keys: "
    "risk_score (float 0..1), category, rationale, cited_evidence (list of doc_ids)."
)


class _LLMDecisionPayload(BaseModel):
    risk_score: float
    category: RiskCategory
    rationale: str = ""
    cited_evidence: list[str] = Field(default_factory=list)

    @field_validator("risk_score")
    @classmethod
    def _validate_finite_unit_interval(cls, value: float) -> float:
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise ValueError("risk_score must be finite and within [0.0, 1.0]")
        return float(value)


class RiskInvestigationOrchestrator:
    """Modular multi-stage investigation pipeline: Triage -> SQL/Graph Evidence -> Policy Retrieval -> Decision."""

    def __init__(
        self,
        tools: ToolRegistry,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.tools = tools
        self.settings = settings or Settings()
        if llm is not None:
            self.llm: LLMClient = llm
        elif self.settings.llm_base_url:
            self.llm = OpenAICompatibleClient(
                model=self.settings.llm_model,
                base_url=self.settings.llm_base_url,
                api_key_env=self.settings.llm_api_key_env,
            )
        else:
            self.llm = RuleBasedBaselineReasoner()
        self._fallback_reasoner = RuleBasedBaselineReasoner()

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
        mode: RetrievalMode = "graph_enhanced_bm25",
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

        if mode == "graph_enhanced_bm25" and triage_res.requires_graph_lookup:
            evidence.tool_calls_attempted += 1
            evidence.graph_signals = self.tools.query_graph_signals(tx)
            evidence.tool_calls_succeeded += 1

        if mode in ("bm25_rag", "graph_enhanced_bm25"):
            evidence.tool_calls_attempted += 1
            query = f"{triage_res.suspected_category.value} {tx.merchant_category} {sanitized.text}"
            graph_ctx = evidence.graph_signals if mode == "graph_enhanced_bm25" else None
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

        payload_json = json.dumps(payload)
        validated, cost_usd, fallback_used = self._call_reasoner_with_fallback(payload_json)
        evidence.llm_fallback_used = fallback_used

        risk_score = validated.risk_score
        verdict = self._score_to_verdict(risk_score)
        category = validated.category
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return RiskDecision(
            tx_id=tx.tx_id,
            risk_score=risk_score,
            verdict=verdict,
            category=category,
            rationale=validated.rationale,
            cited_evidence=validated.cited_evidence,
            latency_ms=elapsed_ms,
            estimated_cost_usd=cost_usd,
            evidence=evidence,
        )

    def _call_reasoner_with_fallback(self, payload_json: str) -> tuple[_LLMDecisionPayload, float, bool]:
        try:
            llm_resp = self.llm.complete(DECISION_SYSTEM_PROMPT, payload_json)
            raw = json.loads(llm_resp.content)
            validated = _LLMDecisionPayload.model_validate(raw)
            return validated, llm_resp.estimated_cost_usd, False
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            ValidationError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            fb_resp = self._fallback_reasoner.complete(DECISION_SYSTEM_PROMPT, payload_json)
            fb_validated = _LLMDecisionPayload.model_validate_json(fb_resp.content)
            fb_validated.rationale = (
                f"Fallback baseline used ({type(exc).__name__}): {fb_validated.rationale}"
            )
            return fb_validated, 0.0, True

    def _score_to_verdict(self, score: float) -> Verdict:
        if score >= self.settings.high_risk_threshold:
            return Verdict.ESCALATE
        if score >= self.settings.review_threshold:
            return Verdict.HOLD
        return Verdict.APPROVE
