from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class Verdict(str, Enum):
    APPROVE = "approve"
    HOLD = "hold"
    ESCALATE = "escalate"


class RiskCategory(str, Enum):
    CARD_TESTING = "card_testing"
    ACCOUNT_TAKEOVER = "account_takeover"
    SELLER_BUST_OUT = "seller_bust_out"
    FRIENDLY_FRAUD = "friendly_fraud"
    LEGITIMATE = "legitimate"


class TransactionRecord(BaseModel):
    tx_id: str
    user_id: str
    merchant_id: str
    card_id: str
    device_id: str
    ip_address: str
    amount: float
    currency: str = "USD"
    merchant_category: str
    region: str
    timestamp_epoch: int
    dispute_text: str = ""
    is_fraud: int = 0
    fraud_pattern: RiskCategory = RiskCategory.LEGITIMATE


class PolicyDocument(BaseModel):
    doc_id: str
    title: str
    category: str
    body: str


class TriageResult(BaseModel):
    tx_id: str
    suspected_category: RiskCategory
    priority: str
    requires_graph_lookup: bool = True


class EvidenceBundle(BaseModel):
    sql_features: dict[str, Any] = Field(default_factory=dict)
    graph_signals: dict[str, Any] = Field(default_factory=dict)
    retrieved_policies: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls_succeeded: int = 0
    tool_calls_attempted: int = 0
    injection_detected: bool = False
    pii_redacted_count: int = 0
    llm_fallback_used: bool = False


class RiskDecision(BaseModel):
    tx_id: str
    risk_score: float = Field(ge=0.0, le=1.0)
    verdict: Verdict
    category: RiskCategory
    rationale: str
    cited_evidence: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    evidence: EvidenceBundle | None = None
