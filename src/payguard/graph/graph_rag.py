import math
import re
from collections import Counter
from typing import Any

from payguard.schemas import PolicyDocument

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class GraphRAGRetriever:
    """BM25 policy retriever augmented with graph-derived entity risk context."""

    def __init__(self, policies: list[PolicyDocument], k1: float = 1.5, b: float = 0.75) -> None:
        self.policies = policies
        self.k1 = k1
        self.b = b
        self._doc_tokens = [_tokenize(f"{p.title} {p.category} {p.body}") for p in policies]
        self._doc_freqs = [Counter(tokens) for tokens in self._doc_tokens]
        self._avg_dl = sum(len(t) for t in self._doc_tokens) / max(len(self._doc_tokens), 1)
        self._idf = self._compute_idf()

    def _compute_idf(self) -> dict[str, float]:
        n_docs = len(self._doc_tokens)
        df: Counter[str] = Counter()
        for freqs in self._doc_freqs:
            for term in freqs:
                df[term] += 1
        return {
            term: math.log(1.0 + (n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def retrieve(
        self,
        query_text: str,
        graph_signals: dict[str, Any] | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        enriched_query = query_text
        if graph_signals:
            hints: list[str] = []
            if graph_signals.get("fraud_ring_suspected"):
                hints.append("shared device card testing")
            if graph_signals.get("neighbor_fraud_rate", 0.0) > 0.25:
                hints.append("account takeover flagged device")
            if graph_signals.get("linked_user_count", 0) >= 3 and graph_signals.get("neighbor_fraud_rate", 0.0) > 0.25:
                hints.append("seller bust out")
            if hints:
                enriched_query = f"{query_text} {' '.join(hints)}"

        q_tokens = _tokenize(enriched_query)
        scored: list[tuple[float, PolicyDocument]] = []
        for idx, policy in enumerate(self.policies):
            score = self._bm25_score(q_tokens, idx)
            scored.append((score, policy))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "category": doc.category,
                "score": round(score, 4),
                "body": doc.body,
            }
            for score, doc in scored[:top_k]
        ]

    def _bm25_score(self, query_tokens: list[str], doc_idx: int) -> float:
        freqs = self._doc_freqs[doc_idx]
        dl = len(self._doc_tokens[doc_idx])
        score = 0.0
        for term in query_tokens:
            tf = freqs.get(term, 0)
            if tf == 0:
                continue
            idf = self._idf.get(term, 0.0)
            denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avg_dl, 1.0)))
            score += idf * (tf * (self.k1 + 1.0)) / denom
        return score
