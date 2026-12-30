from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    db_path: Path = Path("artifacts/payguard.db")
    report_path: Path = Path("artifacts/benchmark_report.json")
    seed: int = 42
    high_risk_threshold: float = 0.72
    review_threshold: float = 0.42
    max_graph_hops: int = 2
    top_k_policies: int = 3
    llm_model: str = "local-calibrated"
    llm_base_url: str | None = None
    llm_api_key_env: str = "PAYGUARD_LLM_API_KEY"
