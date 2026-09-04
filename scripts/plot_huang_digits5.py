from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dsgd_research.reporting import scan_runs
from dsgd_research.utils import resolve_project_path


BENCHMARK_ORDER = [
    "Local",
    "FedAvg",
    "D-SGD (all)",
    "D-SGD (exponential)",
    "D-SGD (meshgrid)",
    "D-SGD (star)",
    "D-SGD (ring)",
]
PLACEMENT_ORDER = ["Ring: random", "Ring: feature-similar adjacent"]
COLORS = {
    "Local": "#8c8c8c",
    "FedAvg": "#1f77b4",
    "D-SGD (all)": "#2ca02c",
    "D-SGD (exponential)": "#9467bd",
    "D-SGD (meshgrid)": "#17becf",
    "D-SGD (star)": "#8c564b",
    "D-SGD (ring)": "#d95f02",
    "Ring: random": "#d95f02",
    "Ring: feature-similar adjacent": "#1b9e77",
}


def _benchmark_label(record) -> str | None:
    if record.method == "local":
        return "Local"
    if record.method == "fedavg":
        return "FedAvg"
    if record.method != "dsgd":
        return None
    order = record.config.get("dataset", {}).get("client_order", "identity")
    if order != "random":
        return None
    return f"D-SGD ({record.topology})"


def _placement_label(record) -> str | None:
    if record.method != "dsgd" or record.topology != "ring":
        return None
    order = record.config.get("dataset", {}).get("client_order", "identity")
    if order == "random":
        return "Ring: random"
    if order == "feature_similarity_greedy":
        return "Ring: feature-similar adjacent"
    return None


def _summary_label(record) -> str | None:
    order = record.config.get("dataset", {}).get("client_order", "identity")
    return _placement_label(record) if order == "feature_similarity_greedy" else _benchmark_label(record)


def _plot(records, figures_root: Path) -> None:
    metrics = [
        ("train_loss", "Train loss"),
        ("mean_train_acc", "Train accuracy"),
        ("mean_global_test_loss", "Global test loss"),
        ("mean_global_test_acc", "Global test accuracy"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), sharex="col")
    row_specs = [
        (_benchmark_label, BENCHMARK_ORDER, "Topology benchmark"),
        (_placement_label, PLACEMENT_ORDER, "Fixed-ring placement ablation"),
    ]
    legend_entries = {}
    for row_idx, (label_fn, label_order, row_title) in enumerate(row_specs):
        for col_idx, (metric, title) in enumerate(metrics):
            axis = axes[row_idx, col_idx]
            for label in label_order:
                frames = []
                for record in records:
                    if label_fn(record) != label or metric not in record.round_df:
                        continue
                    frame = record.round_df[["round", metric]].copy()
                    frame["seed"] = record.seed
                    frames.append(frame)
                if not frames:
                    continue
                combined = pd.concat(frames, ignore_index=True)
                grouped = combined.groupby("round")[metric]
                mean = grouped.mean()
                std = grouped.std().fillna(0.0)
                x = mean.index.to_numpy(dtype=float)
                y = mean.to_numpy(dtype=float)
                spread = std.to_numpy(dtype=float)
                line = axis.plot(x, y, label=label, color=COLORS[label], linewidth=1.9)[0]
                axis.fill_between(x, y - spread, y + spread, color=COLORS[label], alpha=0.12)
                legend_entries[label] = line
            axis.set_title(title if row_idx == 0 else "")
            axis.grid(alpha=0.25, linewidth=0.7)
            axis.set_xlabel("Communication round")
            if "accuracy" in title.lower():
                axis.set_ylim(0.0, 1.0)
        axes[row_idx, 0].set_ylabel(row_title)

    labels = [label for label in BENCHMARK_ORDER + PLACEMENT_ORDER if label in legend_entries]
    handles = [legend_entries[label] for label in labels]
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Digits-5 feature-skew non-IID", y=0.995, fontsize=14)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    stem = figures_root / "huang_digits5_feature_skew_diagnostics"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def _write_summary(records, figures_root: Path) -> None:
    rows = []
    for record in records:
        label = _summary_label(record)
        if label is None or record.round_df.empty:
            continue
        final = record.round_df.iloc[-1]
        placement = record.config.get("client_placement", {})
        rows.append(
            {
                "method": label,
                "seed": record.seed,
                "train_loss": final.get("train_loss", np.nan),
                "train_acc": final.get("mean_train_acc", np.nan),
                "global_test_loss": final.get("mean_global_test_loss", np.nan),
                "global_test_acc": final.get("mean_global_test_acc", np.nan),
                "avg_model_global_test_acc": final.get("avg_model_global_test_acc", np.nan),
                "private_test_acc": final.get("personalized_mean_test_acc", np.nan),
                "consensus_gap": final.get("consensus_gap", np.nan),
                "mean_ring_edge_similarity": placement.get("mean_ring_edge_similarity", np.nan),
            }
        )
    raw = pd.DataFrame(rows)
    raw.to_csv(figures_root / "huang_digits5_runs.csv", index=False)
    if raw.empty:
        return
    summary = (
        raw.groupby("method", sort=False)
        .agg(
            seeds=("seed", "nunique"),
            global_test_acc_mean=("global_test_acc", "mean"),
            global_test_acc_std=("global_test_acc", "std"),
            global_test_loss_mean=("global_test_loss", "mean"),
            avg_model_global_test_acc_mean=("avg_model_global_test_acc", "mean"),
            private_test_acc_mean=("private_test_acc", "mean"),
            consensus_gap_mean=("consensus_gap", "mean"),
            ring_edge_similarity_mean=("mean_ring_edge_similarity", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(figures_root / "huang_digits5_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Huang-style Digits-5 decentralized experiments.")
    parser.add_argument("--outputs-root", default="outputs_huang_digits5")
    parser.add_argument("--figures-root", default="figures_huang_digits5")
    args = parser.parse_args()

    records = [
        record
        for record in scan_runs(args.outputs_root)
        if record.dataset_name == "digits5"
        and record.experiment_name == "huang_digits5_feature_skew"
    ]
    if not records:
        raise SystemExit(f"No Huang Digits-5 runs found under {args.outputs_root}")

    figures_root = resolve_project_path(args.figures_root)
    figures_root.mkdir(parents=True, exist_ok=True)
    _plot(records, figures_root)
    _write_summary(records, figures_root)
    print(f"Saved Huang Digits-5 figures and tables to {figures_root}")


if __name__ == "__main__":
    main()
