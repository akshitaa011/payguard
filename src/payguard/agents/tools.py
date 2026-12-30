from typing import Any

from payguard.data.store import TransactionStore
from payguard.graph.entity_graph import EntityGraph
from payguard.graph.graph_rag import GraphRAGRetriever
from payguard.schemas import TransactionRecord


class ToolRegistry:
    """Typed tool surface exposed to the investigation agents."""

    def __init__(
        self,
        store: TransactionStore,
        graph: EntityGraph,
        retriever: GraphRAGRetriever,
        max_hops: int = 2,
        top_k_policies: int = 3,
    ) -> None:
        self.store = store
        self.graph = graph
        self.retriever = retriever
        self.max_hops = max_hops
        self.top_k_policies = top_k_policies

    def query_sql_features(self, tx_id: str) -> dict[str, Any]:
        return self.store.query_risk_features(tx_id)

    def query_graph_signals(self, tx: TransactionRecord) -> dict[str, Any]:
        return self.graph.compute_graph_signals(tx, max_hops=self.max_hops)

    def retrieve_policies(
        self,
        query_text: str,
        graph_signals: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return self.retriever.retrieve(
            query_text=query_text,
            graph_signals=graph_signals,
            top_k=self.top_k_policies,
        )
