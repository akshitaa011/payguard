from collections import defaultdict, deque
from typing import Any

from payguard.schemas import TransactionRecord


class EntityGraph:
    """Heterogeneous entity graph linking users, cards, devices, IPs, and merchants."""

    def __init__(self) -> None:
        self.adj: dict[str, set[str]] = defaultdict(set)
        self.node_types: dict[str, str] = {}
        self.entity_tx_counts: dict[str, int] = defaultdict(int)
        self.entity_fraud_counts: dict[str, int] = defaultdict(int)

    @classmethod
    def from_transactions(cls, records: list[TransactionRecord]) -> "EntityGraph":
        graph = cls()
        for tx in records:
            graph.add_transaction(tx)
        return graph

    def add_transaction(self, tx: TransactionRecord) -> None:
        entities = [
            (f"user:{tx.user_id}", "user"),
            (f"card:{tx.card_id}", "card"),
            (f"device:{tx.device_id}", "device"),
            (f"ip:{tx.ip_address}", "ip"),
            (f"merchant:{tx.merchant_id}", "merchant"),
        ]
        for node_id, ntype in entities:
            self.node_types[node_id] = ntype
            self.entity_tx_counts[node_id] += 1
            if tx.is_fraud:
                self.entity_fraud_counts[node_id] += 1

        user_node = entities[0][0]
        device_node = entities[2][0]
        for node_id, _ in entities[1:]:
            self._add_edge(user_node, node_id)
        self._add_edge(device_node, f"card:{tx.card_id}")
        self._add_edge(device_node, f"ip:{tx.ip_address}")

    def _add_edge(self, u: str, v: str) -> None:
        if u == v:
            return
        self.adj[u].add(v)
        self.adj[v].add(u)

    def k_hop_neighbors(
        self,
        start_node: str,
        max_hops: int = 2,
        exclude_types: set[str] | None = None,
    ) -> dict[str, int]:
        if start_node not in self.adj:
            return {}
        visited: dict[str, int] = {start_node: 0}
        queue: deque[str] = deque([start_node])
        while queue:
            cur = queue.popleft()
            dist = visited[cur]
            if dist >= max_hops:
                continue
            for nxt in self.adj[cur]:
                if exclude_types and self.node_types.get(nxt) in exclude_types:
                    continue
                if nxt not in visited:
                    visited[nxt] = dist + 1
                    queue.append(nxt)
        visited.pop(start_node, None)
        return visited

    def compute_graph_signals(self, tx: TransactionRecord, max_hops: int = 2) -> dict[str, Any]:
        user_node = f"user:{tx.user_id}"
        device_node = f"device:{tx.device_id}"
        ip_node = f"ip:{tx.ip_address}"
        merchant_node = f"merchant:{tx.merchant_id}"

        # Exclude merchant hubs so unrelated shoppers at the same merchant do not form false rings.
        user_neighborhood = self.k_hop_neighbors(user_node, max_hops=max_hops, exclude_types={"merchant"})
        device_neighborhood = self.k_hop_neighbors(device_node, max_hops=max_hops, exclude_types={"merchant"})

        combined_nodes = set(user_neighborhood) | set(device_neighborhood)
        linked_users = [n for n in combined_nodes if self.node_types.get(n) == "user" and n != user_node]
        linked_cards = [n for n in combined_nodes if self.node_types.get(n) == "card"]
        linked_devices = [n for n in combined_nodes if self.node_types.get(n) == "device"]

        # Subtract current transaction's label to avoid target leakage during evaluation.
        prior_fraud_hits = 0
        prior_total_hits = 0
        for node in (device_node, ip_node, merchant_node):
            total = max(self.entity_tx_counts.get(node, 0) - 1, 0)
            fraud = max(self.entity_fraud_counts.get(node, 0) - tx.is_fraud, 0)
            prior_total_hits += total
            prior_fraud_hits += fraud

        neighbor_fraud_rate = round(prior_fraud_hits / max(prior_total_hits, 1), 4)
        device_degree = len(self.adj.get(device_node, set()))
        ip_degree = len(self.adj.get(ip_node, set()))

        return {
            "two_hop_entity_count": len(combined_nodes),
            "linked_user_count": len(linked_users),
            "linked_card_count": len(linked_cards),
            "linked_device_count": len(linked_devices),
            "device_degree": device_degree,
            "ip_degree": ip_degree,
            "neighbor_fraud_rate": neighbor_fraud_rate,
            "fraud_ring_suspected": len(linked_users) >= 3 or device_degree >= 5,
        }
