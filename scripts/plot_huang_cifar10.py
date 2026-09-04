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
PLACEMENT_ORDER = ["Ring: random", "Ring: similar adjacent"]
COLORS = {
    "Local": "#8c8c8c",
    "FedAvg": "#1f77b4",
    "D-SGD (all)": "#2ca02c",
    "D-SGD (exponential)": "#9467bd",
    "D-SGD (meshgrid)": "#17becf",
    "D-SGD (star)": "#8c564b",
    "D-SGD (ring)": "#d95f02",
    "Ring: random": "#d95f02",
    "Ring: similar adjacent": "#1b9e77",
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
    if order == "label_similarity_greedy":
        return "Ring: similar adjacent"
    return None


def _summary_label(record) -> str | None:
    return _placement_label(record) if record.config.get("dataset", {}).get("client_order") == "label_similarity_greedy" else _benchmark_label(record)


def _partition_title(partition: str, dataset: str) -> str:
    display_name = "CIFAR-10" if dataset == "cifar10" else "CIFAR-100"
    if partition == "pathological":
        classes_per_client = 8 if dataset == "cifar10" else 20
        return f"{display_name} pathological non-IID ({classes_per_client} classes/client)"
    return f"{display_name} Dirichlet non-IID (alpha=0.8)"


def _plot_partition(records, partition: str, dataset: str, figures_root: Path) -> None:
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
                marker = "o" if len(x) == 1 else None
                line = axis.plot(
                    x,
                    y,
                    label=label,
                    color=COLORS[label],
                    linewidth=1.9,
                    marker=marker,
                )[0]
                axis.fill_between(x, y - spread, y + spread, color=COLORS[label], alpha=0.12)
                legend_entries[label] = line
            axis.set_title(title if row_idx == 0 else "")
            axis.grid(alpha=0.25, linewidth=0.7)
            axis.set_xlabel("Communication round")
            if "accuracy" in title.lower():
                if dataset == "cifar10":
                    axis.set_ylim(0.0, 1.0)
                else:
                    _, upper = axis.get_ylim()
                    axis.set_ylim(0.0, min(1.0, max(0.15, upper)))
        axes[row_idx, 0].set_ylabel(row_title)

    labels = [label for label in BENCHMARK_ORDER + PLACEMENT_ORDER if label in legend_entries]
    handles = [legend_entries[label] for label in labels]
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle(_partition_title(partition, dataset), y=0.995, fontsize=14)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    stem = figures_root / f"huang_{dataset}_{partition}_diagnostics"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def _write_summary(records, dataset: str, figures_root: Path) -> None:
    rows = []
    for record in records:
        label = _summary_label(record)
        if label is None or record.round_df.empty:
            continue
        final = record.round_df.iloc[-1]
        placement = record.config.get("client_placement", {})
        rows.append(
            {
                "partition": record.partition,
                "method": label,
                "seed": record.seed,
                "train_loss": final.get("train_loss", np.nan),
                "train_acc": final.get("mean_train_acc", np.nan),
                "global_test_loss": final.get("mean_global_test_loss", np.nan),
                "global_test_acc": final.get("mean_global_test_acc", np.nan),
                "private_test_acc": final.get("personalized_mean_test_acc", np.nan),
                "consensus_gap": final.get("consensus_gap", np.nan),
                "mean_ring_edge_similarity": placement.get("mean_ring_edge_similarity", np.nan),
            }
        )
    raw = pd.DataFrame(rows)
    raw.to_csv(figures_root / f"huang_{dataset}_runs.csv", index=False)
    if raw.empty:
        return
    summary = (
        raw.groupby(["partition", "method"], sort=False)
        .agg(
            seeds=("seed", "nunique"),
            global_test_acc_mean=("global_test_acc", "mean"),
            global_test_acc_std=("global_test_acc", "std"),
            global_test_loss_mean=("global_test_loss", "mean"),
            private_test_acc_mean=("private_test_acc", "mean"),
            consensus_gap_mean=("consensus_gap", "mean"),
            ring_edge_similarity_mean=("mean_ring_edge_similarity", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(figures_root / f"huang_{dataset}_summary.csv", index=False)


def main(default_dataset: str = "cifar10") -> None:
    parser = argparse.ArgumentParser(description="Plot Huang-style CIFAR decentralized experiments.")
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"), default=default_dataset)
    parser.add_argument("--outputs-root", default=None)
    parser.add_argument("--figures-root", default=None)
    args = parser.parse_args()
    args.outputs_root = args.outputs_root or f"outputs_huang_{args.dataset}"
    args.figures_root = args.figures_root or f"figures_huang_{args.dataset}"

    records = [
        record
        for record in scan_runs(args.outputs_root)
        if record.dataset_name == args.dataset
        and record.experiment_name.startswith(f"huang_{args.dataset}_")
    ]
    if not records:
        raise SystemExit(f"No Huang {args.dataset.upper()} runs found under {args.outputs_root}")

    figures_root = resolve_project_path(args.figures_root)
    figures_root.mkdir(parents=True, exist_ok=True)
    for partition in ("pathological", "dirichlet"):
        selected = [record for record in records if record.partition == partition]
        if selected:
            _plot_partition(selected, partition, args.dataset, figures_root)
    _write_summary(records, args.dataset, figures_root)
    print(f"Saved Huang {args.dataset.upper()} figures and tables to {figures_root}")


if __name__ == "__main__":
    main()
