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
PLACEMENT_ORDER = [
    "Clustered",
    "Random",
    "Alternating",
]
COLORS = {
    "Local": "#6f6f6f",
    "FedAvg": "#2166ac",
    "D-SGD (all)": "#1b9e77",
    "D-SGD (exponential)": "#7570b3",
    "D-SGD (meshgrid)": "#00a6a6",
    "D-SGD (star)": "#a6761d",
    "D-SGD (ring)": "#d95f02",
    "Random": "#d95f02",
    "Clustered": "#1b9e77",
    "Alternating": "#c51b7d",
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
    labels = {
        "random": "Random",
        "domain_grouped": "Clustered",
        "domain_clustered": "Clustered",
        "domain_alternating": "Alternating",
    }
    return labels.get(order)


def _summary_label(record) -> str | None:
    placement_label = _placement_label(record)
    if placement_label and placement_label != "Random":
        return placement_label
    return _benchmark_label(record)


def _plot(
    records,
    figures_root: Path,
    placement_only: bool,
    prefix: str,
    figure_title: str,
) -> None:
    round_ticks = sorted(
        {
            int(round_idx)
            for record in records
            for round_idx in record.round_df["round"].tolist()
            if round_idx > 0
        }
    )
    benchmark_metrics = [
        ("train_loss", "Train loss"),
        ("mean_train_acc", "Train accuracy"),
        ("mean_global_test_loss", "Global test loss"),
        ("mean_global_test_acc", "Global test accuracy"),
    ]
    placement_metrics = [
        ("train_loss", "Train loss"),
        ("mean_train_acc", "Train accuracy"),
        ("personalized_mean_test_loss", "Own-domain test loss"),
        ("personalized_mean_test_acc", "Own-domain test accuracy"),
    ]
    if placement_only:
        fig, flat_axes = plt.subplots(1, 4, figsize=(18, 4.8))
        axes = np.asarray(flat_axes).reshape(1, 4)
        row_specs = [
            (_placement_label, PLACEMENT_ORDER, "Fixed-ring, no BatchNorm", placement_metrics)
        ]
    else:
        fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), sharex="col")
        row_specs = [
            (_benchmark_label, BENCHMARK_ORDER, "Topology benchmark", benchmark_metrics),
            (_placement_label, PLACEMENT_ORDER, "Fixed-ring placement", placement_metrics),
        ]
    legend_entries = {}
    for row_idx, (label_fn, label_order, row_title, metrics) in enumerate(row_specs):
        for col_idx, (metric, axis_title) in enumerate(metrics):
            axis = axes[row_idx, col_idx]
            plotted_bounds = []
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
                line = axis.plot(
                    x,
                    y,
                    color=COLORS[label],
                    linewidth=1.9,
                    marker="o",
                    markersize=3.2,
                    label=label,
                )[0]
                axis.fill_between(x, y - spread, y + spread, color=COLORS[label], alpha=0.12)
                plotted_bounds.extend((y - spread).tolist())
                plotted_bounds.extend((y + spread).tolist())
                legend_entries[label] = line
            axis.set_title(axis_title)
            axis.grid(alpha=0.25, linewidth=0.7)
            axis.set_xscale("log")
            axis.set_xticks(round_ticks)
            axis.set_xticklabels([str(round_idx) for round_idx in round_ticks])
            axis.set_xlabel("Communication round (log scale)")
            if metric == "mean_train_acc":
                axis.set_ylim(0.0, 1.0)
            elif "accuracy" in axis_title.lower() and plotted_bounds:
                lower = max(0.0, min(plotted_bounds) - 0.03)
                upper = min(1.0, max(plotted_bounds) + 0.03)
                axis.set_ylim(lower, upper)
        axes[row_idx, 0].set_ylabel(row_title)

    legend_order = PLACEMENT_ORDER if placement_only else BENCHMARK_ORDER + PLACEMENT_ORDER
    labels = [label for label in legend_order if label in legend_entries]
    handles = [legend_entries[label] for label in labels]
    fig.legend(handles, labels, loc="lower center", ncol=min(5, len(labels)), frameon=False)
    fig.suptitle(figure_title, y=0.995, fontsize=14)
    bottom = 0.14 if placement_only else 0.1
    fig.tight_layout(rect=(0, bottom, 1, 0.94))
    stem = figures_root / f"{prefix}_diagnostics"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def _write_summaries(
    records,
    figures_root: Path,
    prefix: str,
    placement_only: bool,
) -> None:
    rows = []
    for record in records:
        label = _placement_label(record) if placement_only else _summary_label(record)
        if label is None:
            continue
        placement = record.config.get("client_placement", {})
        factor_path = record.seed_dir / "topology_factor.csv"
        factor_by_horizon = {}
        if factor_path.exists():
            factor_frame = pd.read_csv(factor_path)
            factor_by_horizon = {
                int(horizon): {
                    "signal_exposure": values["signal_exposure"].mean(),
                    "diffusion_energy": values["diffusion_energy"].mean(),
                    "topology_factor": values["topology_factor"].mean(),
                }
                for horizon, values in factor_frame.groupby("horizon")
            }
        for _, values in record.round_df.iterrows():
            horizon = int(values["round"])
            factors = factor_by_horizon.get(horizon, {})
            rows.append(
                {
                    "method": label,
                    "seed": record.seed,
                    "round": horizon,
                    "train_loss": values.get("train_loss", np.nan),
                    "train_acc": values.get("mean_train_acc", np.nan),
                    "global_test_loss": values.get("mean_global_test_loss", np.nan),
                    "global_test_acc": values.get("mean_global_test_acc", np.nan),
                    "own_domain_test_loss": values.get(
                        "personalized_mean_test_loss", np.nan
                    ),
                    "own_domain_test_acc": values.get(
                        "personalized_mean_test_acc", np.nan
                    ),
                    "consensus_gap": values.get("consensus_gap", np.nan),
                    "spectral_gap": record.spectral_gap,
                    "mean_ring_edge_similarity": placement.get(
                        "mean_ring_edge_similarity", np.nan
                    ),
                    "same_type_ring_fraction": placement.get(
                        "same_type_ring_fraction", np.nan
                    ),
                    "signal_exposure": factors.get("signal_exposure", np.nan),
                    "diffusion_energy": factors.get("diffusion_energy", np.nan),
                    "topology_factor": factors.get("topology_factor", np.nan),
                }
            )
    raw = pd.DataFrame(rows)
    raw.to_csv(figures_root / f"{prefix}_runs.csv", index=False)
    if raw.empty:
        return

    checkpoint_summary = (
        raw.groupby(["method", "round"], sort=False)
        .agg(
            seeds=("seed", "nunique"),
            global_test_acc_mean=("global_test_acc", "mean"),
            global_test_acc_std=("global_test_acc", "std"),
            global_test_loss_mean=("global_test_loss", "mean"),
            own_domain_test_acc_mean=("own_domain_test_acc", "mean"),
            own_domain_test_acc_std=("own_domain_test_acc", "std"),
            own_domain_test_loss_mean=("own_domain_test_loss", "mean"),
            train_acc_mean=("train_acc", "mean"),
            train_loss_mean=("train_loss", "mean"),
            consensus_gap_mean=("consensus_gap", "mean"),
            spectral_gap=("spectral_gap", "mean"),
            ring_edge_similarity=("mean_ring_edge_similarity", "mean"),
            same_type_ring_fraction=("same_type_ring_fraction", "mean"),
            signal_exposure=("signal_exposure", "mean"),
            diffusion_energy=("diffusion_energy", "mean"),
            topology_factor=("topology_factor", "mean"),
        )
        .reset_index()
    )
    checkpoint_summary.to_csv(
        figures_root / f"{prefix}_checkpoints.csv", index=False
    )

    final_rows = raw.loc[raw.groupby(["method", "seed"])["round"].idxmax()]
    final_summary = (
        final_rows.groupby("method", sort=False)
        .agg(
            seeds=("seed", "nunique"),
            final_round=("round", "max"),
            global_test_acc_mean=("global_test_acc", "mean"),
            global_test_acc_std=("global_test_acc", "std"),
            global_test_loss_mean=("global_test_loss", "mean"),
            own_domain_test_acc_mean=("own_domain_test_acc", "mean"),
            own_domain_test_acc_std=("own_domain_test_acc", "std"),
            own_domain_test_loss_mean=("own_domain_test_loss", "mean"),
            train_acc_mean=("train_acc", "mean"),
            train_loss_mean=("train_loss", "mean"),
            consensus_gap_mean=("consensus_gap", "mean"),
            spectral_gap=("spectral_gap", "mean"),
            ring_edge_similarity=("mean_ring_edge_similarity", "mean"),
            same_type_ring_fraction=("same_type_ring_fraction", "mean"),
            signal_exposure=("signal_exposure", "mean"),
            diffusion_energy=("diffusion_energy", "mean"),
            topology_factor=("topology_factor", "mean"),
        )
        .reset_index()
    )
    final_summary.to_csv(figures_root / f"{prefix}_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot topology-sensitive Digits-5 experiments.")
    parser.add_argument("--outputs-root", default="outputs_maintex_digits5_topology")
    parser.add_argument("--figures-root", default="figures_maintex_digits5_topology")
    parser.add_argument("--experiment-name", default="maintex_digits5_topology")
    parser.add_argument("--placement-only", action="store_true")
    parser.add_argument("--prefix", default="maintex_digits5_topology")
    parser.add_argument(
        "--title",
        default="Digits-5 topology-sensitive setting (20 clients, full-batch)",
    )
    args = parser.parse_args()

    records = [
        record
        for record in scan_runs(args.outputs_root)
        if record.dataset_name == "digits5"
        and record.experiment_name == args.experiment_name
    ]
    if not records:
        raise SystemExit(f"No topology-sensitive Digits-5 runs found under {args.outputs_root}")

    figures_root = resolve_project_path(args.figures_root)
    figures_root.mkdir(parents=True, exist_ok=True)
    _plot(records, figures_root, args.placement_only, args.prefix, args.title)
    _write_summaries(records, figures_root, args.prefix, args.placement_only)
    print(f"Saved topology-sensitive Digits-5 figures and tables to {figures_root}")


if __name__ == "__main__":
    main()
