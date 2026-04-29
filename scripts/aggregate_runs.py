from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate seed summaries into a single CSV.")
    parser.add_argument("--experiment-root", required=True, help="Path like outputs/exp_name")
    parser.add_argument("--output", default=None, help="Optional output CSV path")
    args = parser.parse_args()

    root = Path(args.experiment_root)
    summaries = []
    for seed_dir in sorted(root.glob("seed_*")):
        summary_path = seed_dir / "summary.json"
        rounds_path = seed_dir / "metrics_round.csv"
        if not summary_path.exists() or not rounds_path.exists():
            continue
        round_df = pd.read_csv(rounds_path)
        last_row = round_df.iloc[-1].to_dict()
        last_row["seed"] = seed_dir.name.replace("seed_", "")
        summaries.append(last_row)
    if not summaries:
        raise SystemExit("No run summaries found.")
    df = pd.DataFrame(summaries)
    output = Path(args.output) if args.output else root / "aggregated_metrics.csv"
    df.to_csv(output, index=False)
    print(f"Saved aggregated metrics to {output}")


if __name__ == "__main__":
    main()
