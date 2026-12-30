import argparse
import json
from pathlib import Path

from payguard.config import Settings
from payguard.eval.benchmark import run_ablation_benchmark, run_multiseed_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PayGuard ablation benchmark.")
    parser.add_argument("--n-transactions", type=int, default=400)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--report-path", type=Path, default=Path("artifacts/benchmark_report.json"))
    args = parser.parse_args()

    if len(args.seeds) > 1:
        report = run_multiseed_benchmark(
            n_transactions=args.n_transactions,
            seeds=tuple(args.seeds),
            report_path=args.report_path,
        )
    else:
        cfg = Settings(seed=args.seeds[0], report_path=args.report_path)
        report = run_ablation_benchmark(
            n_transactions=args.n_transactions,
            settings=cfg,
            save_report=True,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
