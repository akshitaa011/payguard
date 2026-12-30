import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


class LLMClient(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse: ...


class OpenAICompatibleClient:
    """HTTP client for OpenAI, vLLM, or local OpenAI-compatible inference servers."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key_env: str = "PAYGUARD_LLM_API_KEY",
        cost_per_1k_input: float = 0.00015,
        cost_per_1k_output: float = 0.0006,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.cost_per_1k_input = cost_per_1k_input
        self.cost_per_1k_output = cost_per_1k_output
        self.timeout_s = timeout_s

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("LLM API response missing non-empty 'choices' list")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ValueError("LLM API response missing string 'choices[0].message.content'")

        usage = body.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", len(user_prompt) // 4))
        out_tok = int(usage.get("completion_tokens", 120))
        cost = (in_tok / 1000.0) * self.cost_per_1k_input + (out_tok / 1000.0) * self.cost_per_1k_output
        return LLMResponse(
            content=content,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=round(cost, 6),
        )


class RuleBasedBaselineReasoner:
    """Deterministic rule-based baseline for reproducible offline ablations without an LLM."""

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        data = json.loads(user_prompt)
        sql = data.get("sql_features", {})
        graph = data.get("graph_signals", {})
        policies = data.get("retrieved_policies", [])
        dispute = data.get("sanitized_dispute", "")
        injection_detected = bool(data.get("injection_detected", False))

        score = 0.08
        reasons: list[str] = []
        cited: list[str] = [p["doc_id"] for p in policies[:2] if "doc_id" in p]

        amount = float(sql.get("amount", 0.0))
        user_1h = int(sql.get("user_1h_count", 0))
        dev_cards = int(sql.get("device_distinct_cards", 0))
        dev_users = int(sql.get("device_distinct_users", 0))
        amt_ratio = float(sql.get("amount_to_user_avg_ratio", 1.0))
        dispute_rate = float(sql.get("merchant_dispute_rate", 0.0))

        if amount < 15.0 and (user_1h >= 3 or dev_cards >= 3):
            score += 0.42
            reasons.append(f"micro-tx velocity (1h={user_1h}, device_cards={dev_cards})")
        if amt_ratio > 2.5 and dev_users >= 2:
            score += 0.30
            reasons.append(f"amount spike ({amt_ratio}x avg) on shared device")
        if dispute_rate > 0.15 and amount > 500.0:
            score += 0.28
            reasons.append(f"elevated merchant dispute rate ({dispute_rate:.2%})")

        if graph:
            ring = bool(graph.get("fraud_ring_suspected", False))
            nbr_fraud = float(graph.get("neighbor_fraud_rate", 0.0))
            linked_users = int(graph.get("linked_user_count", 0))
            if ring:
                score += 0.24
                reasons.append(f"2-hop fraud ring ({linked_users} linked users)")
            if nbr_fraud > 0.20:
                score += min(0.32, nbr_fraud * 0.65)
                reasons.append(f"neighbor fraud density={nbr_fraud:.2f}")

        if "unauthorized" in dispute.lower() or "shell-issued" in dispute.lower():
            score += 0.15
            reasons.append("high-risk dispute narrative")
        if injection_detected:
            score += 0.18
            reasons.append("adversarial prompt-injection attempt detected in text")

        score = max(0.01, min(0.99, round(score, 4)))

        if amount < 15.0 and dev_cards >= 3:
            category = "card_testing"
        elif dispute_rate > 0.15 and amount > 500.0:
            category = "seller_bust_out"
        elif score >= 0.42:
            category = "account_takeover"
        else:
            category = "legitimate"

        rationale = (
            "Flagged due to " + "; ".join(reasons) + "."
            if reasons
            else "Consistent user/device history with low graph risk."
        )

        out = json.dumps(
            {
                "risk_score": score,
                "category": category,
                "rationale": rationale,
                "cited_evidence": cited,
            }
        )
        in_tok = len(system_prompt + user_prompt) // 4
        out_tok = len(out) // 4
        return LLMResponse(
            content=out,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=0.0,
        )
