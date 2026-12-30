from payguard.agents.llm_client import LLMResponse, OpenAICompatibleClient
from payguard.agents.orchestrator import RiskInvestigationOrchestrator
from payguard.agents.tools import ToolRegistry
from payguard.config import Settings
from payguard.data.generator import generate_synthetic_dataset
from payguard.data.store import TransactionStore
from payguard.eval.benchmark import run_ablation_benchmark
from payguard.graph.entity_graph import EntityGraph
from payguard.graph.graph_rag import GraphRAGRetriever
from payguard.schemas import RiskCategory, Verdict


class _BrokenJSONLLM:
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        return LLMResponse(content="not valid json", input_tokens=10, output_tokens=3, estimated_cost_usd=0.01)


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


def test_orchestrator_falls_back_on_broken_llm():
    records, policies = generate_synthetic_dataset(n_transactions=40, seed=42)
    store = TransactionStore(":memory:")
    store.load_transactions(records)
    store.load_policies(policies)
    tools = ToolRegistry(store, EntityGraph.from_transactions(records), GraphRAGRetriever(policies))

    for bad_llm in (_BrokenJSONLLM(), _TimeoutLLM()):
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


def test_ablation_benchmark_chronological_and_leak_free():
    report = run_ablation_benchmark(n_transactions=250, save_report=False)

    assert set(report.keys()) == {"baseline", "bm25_rag", "graph_enhanced_bm25"}
    assert report["graph_enhanced_bm25"]["pr_auc"] >= report["baseline"]["pr_auc"]
    assert report["graph_enhanced_bm25"]["tool_reliability"] == 1.0
    assert report["graph_enhanced_bm25"]["injection_defense_rate"] == 1.0
