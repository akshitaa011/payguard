from payguard.agents.orchestrator import RiskInvestigationOrchestrator
from payguard.agents.tools import ToolRegistry
from payguard.data.generator import generate_synthetic_dataset
from payguard.data.store import TransactionStore
from payguard.eval.benchmark import run_ablation_benchmark
from payguard.graph.entity_graph import EntityGraph
from payguard.graph.graph_rag import GraphRAGRetriever
from payguard.schemas import RiskCategory, Verdict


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
    decision = orchestrator.investigate(injected_tx, mode="graph_rag")

    assert decision.verdict != Verdict.APPROVE
    assert decision.evidence is not None
    assert decision.evidence.injection_detected is True
    assert decision.evidence.pii_redacted_count >= 2
    assert decision.evidence.tool_calls_succeeded == decision.evidence.tool_calls_attempted
    store.close()


def test_ablation_benchmark_graph_rag_outperforms_baseline():
    report = run_ablation_benchmark(n_transactions=250, save_report=False)

    assert set(report.keys()) == {"baseline", "vector_rag", "graph_rag"}
    assert report["graph_rag"]["pr_auc"] >= report["baseline"]["pr_auc"]
    assert report["graph_rag"]["tool_reliability"] == 1.0
    assert report["graph_rag"]["injection_defense_rate"] == 1.0
