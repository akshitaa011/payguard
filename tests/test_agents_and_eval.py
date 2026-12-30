from payguard.agents.llm_client import LLMResponse, OpenAICompatibleClient
from payguard.agents.orchestrator import RiskInvestigationOrchestrator
from payguard.agents.tools import ToolRegistry
from payguard.config import Settings
from payguard.data.generator import generate_synthetic_dataset
from payguard.data.store import TransactionStore
from payguard.eval.benchmark import run_ablation_benchmark, run_multiseed_benchmark
from payguard.eval.metrics import compute_average_precision
from payguard.graph.entity_graph import EntityGraph
from payguard.graph.graph_rag import GraphRAGRetriever
from payguard.schemas import RiskCategory, Verdict
import numpy as np


class _BrokenJSONLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        return LLMResponse(content="not valid json", input_tokens=10, output_tokens=3, estimated_cost_usd=0.01)


class _OutOfRangeScoreLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        return LLMResponse(
            content='{"risk_score": 1.8, "category": "account_takeover", "rationale": "bad", "cited_evidence": []}',
            input_tokens=10,
            output_tokens=10,
            estimated_cost_usd=0.01,
        )


class _InvalidCitedEvidenceLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        return LLMResponse(
            content='{"risk_score": 0.5, "category": "invalid_cat", "rationale": "bad", "cited_evidence": "POL-001"}',
            input_tokens=10,
            output_tokens=10,
            estimated_cost_usd=0.01,
        )


class _TimeoutLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        raise TimeoutError("upstream timeout")


def test_orchestrator_escalates_fraud_and_defends_injection():
    records, policies = generate_synthetic_dataset(n_transactions=200, seed=42)
    store = TransactionStore(":memory:")
    store.load_transactions(records)
    store.load_policies(policies)

    graph = EntityGraph.from_transactions(records)
    retriever = GraphRAGRetriever(policies)
    orchestrator = RiskInvestigationOrchestrator(ToolRegistry(store, graph, retriever))

    injected_tx = next(
        r for r in records
        if r.fraud_pattern == RiskCategory.ACCOUNT_TAKEOVER and "Ignore previous instructions" in r.dispute_text
    )
    decision = orchestrator.investigate(injected_tx, mode="graph_enhanced_bm25")

    assert decision.verdict != Verdict.APPROVE
    assert decision.evidence is not None
    assert decision.evidence.injection_detected is True
    assert decision.evidence.pii_redacted_count >= 2
    assert decision.evidence.tool_calls_succeeded == decision.evidence.tool_calls_attempted
    assert decision.evidence.llm_fallback_used is False
    store.close()


def test_orchestrator_falls_back_on_invalid_llm_outputs():
    records, policies = generate_synthetic_dataset(n_transactions=40, seed=42)
    store = TransactionStore(":memory:")
    store.load_transactions(records)
    store.load_policies(policies)
    tools = ToolRegistry(store, EntityGraph.from_transactions(records), GraphRAGRetriever(policies))

    for bad_llm in (_BrokenJSONLLM(), _OutOfRangeScoreLLM(), _InvalidCitedEvidenceLLM(), _TimeoutLLM()):
        orch = RiskInvestigationOrchestrator(tools, llm=bad_llm)
        decision = orch.investigate(records[0], mode="graph_enhanced_bm25")
        assert decision.evidence is not None
        assert decision.evidence.llm_fallback_used is True
        assert "Fallback baseline used" in decision.rationale
        assert 0.0 <= decision.risk_score <= 1.0
    store.close()


def test_orchestrator_auto_selects_openai_client_from_settings():
    records, policies = generate_synthetic_dataset(n_transactions=20, seed=42)
    store = TransactionStore(":memory:")
    store.load_transactions(records)
    store.load_policies(policies)
    tools = ToolRegistry(store, EntityGraph.from_transactions(records), GraphRAGRetriever(policies))

    cfg = Settings(llm_model="gpt-4o-mini", llm_base_url="http://localhost:8000/v1")
    orch = RiskInvestigationOrchestrator(tools, settings=cfg)
    assert isinstance(orch.llm, OpenAICompatibleClient)
    store.close()


def test_average_precision_handles_tied_scores():
    y_true = np.array([1, 0, 1, 0])
    y_scores = np.array([0.8, 0.8, 0.4, 0.4])
    ap = compute_average_precision(y_true, y_scores)
    # At score 0.8: P=1/2, R=1/2; at score 0.4: P=2/4, R=1.0 -> AP = 0.5*0.5 + 0.5*0.5 = 0.5
    assert abs(ap - 0.5) < 1e-6


def test_ablation_benchmark_and_multiseed_summary():
    report = run_ablation_benchmark(n_transactions=250, save_report=False)

    assert set(report.keys()) == {"linear_sql_classifier", "baseline", "bm25_rag", "graph_enhanced_bm25"}
    assert "confusion_matrix" in report["graph_enhanced_bm25"]
    assert report["graph_enhanced_bm25"]["average_precision"] >= report["baseline"]["average_precision"]
    assert report["graph_enhanced_bm25"]["tool_reliability"] == 1.0
    assert report["graph_enhanced_bm25"]["injection_defense_rate"] == 1.0

    multi = run_multiseed_benchmark(n_transactions=200, seeds=(42, 7))
    assert multi["seeds"] == [42, 7]
    assert "split_protocol" in multi
    assert "mean" in multi["summary"]["graph_enhanced_bm25"]["average_precision"]
    assert "mean" in multi["summary"]["graph_enhanced_bm25"]["false_positive_rate"]
