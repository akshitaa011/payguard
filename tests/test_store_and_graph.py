from payguard.data.generator import generate_synthetic_dataset
from payguard.data.store import TransactionStore
from payguard.graph.entity_graph import EntityGraph
from payguard.schemas import RiskCategory


def test_sql_velocity_and_store_roundtrip():
    records, policies = generate_synthetic_dataset(n_transactions=120, seed=7)
    store = TransactionStore(":memory:")
    store.load_transactions(records)
    store.load_policies(policies)

    loaded = store.list_transactions()
    assert len(loaded) == 120
    assert len(store.list_policies()) == len(policies)

    features = store.query_risk_features(loaded[10].tx_id)
    assert features["tx_id"] == loaded[10].tx_id
    assert features["user_1h_count"] >= 1
    assert features["device_distinct_users"] >= 1
    store.close()


def test_entity_graph_detects_fraud_ring():
    records, _ = generate_synthetic_dataset(n_transactions=250, seed=42)
    graph = EntityGraph.from_transactions(records)

    ring_tx = next(r for r in records if r.fraud_pattern == RiskCategory.CARD_TESTING)
    signals = graph.compute_graph_signals(ring_tx, max_hops=2)

    assert signals["two_hop_entity_count"] > 4
    assert signals["linked_user_count"] >= 3
    assert signals["fraud_ring_suspected"] is True
    assert 0.0 <= signals["neighbor_fraud_rate"] <= 1.0
