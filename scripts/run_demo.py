import argparse
import json
from pathlib import Path

from payguard.config import Settings
from payguard.eval.benchmark import run_ablation_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PayGuard GraphRAG ablation benchmark.")
    parser.add_argument("--n-transactions", type=int, default=400)
    parser.add_argument("--report-path", type=Path, default=Path("artifacts/benchmark_report.json"))
    args = parser.parse_args()

    cfg = Settings(report_path=args.report_path)
    report = run_ablation_benchmark(n_transactions=args.n_transactions, settings=cfg, save_report=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
