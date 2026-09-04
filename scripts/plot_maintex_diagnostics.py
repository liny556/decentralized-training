from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LABELS = {
    ("local", "single"): "Local",
    ("fedavg", "fedavg"): "FedAvg",
    ("dsgd", "all"): "D-SGD (all)",
    ("dsgd", "exponential"): "D-SGD (exponential)",
    ("dsgd", "meshgrid"): "D-SGD (meshgrid)",
    ("dsgd", "ring"): "D-SGD (ring)",
    ("dsgd", "star"): "D-SGD (star)",
}
ORDER = [
    "Local",
    "FedAvg",
    "D-SGD (all)",
    "D-SGD (exponential)",
    "D-SGD (meshgrid)",
    "D-SGD (ring)",
    "D-SGD (star)",
]
COLORS = {
    "Local": "#4C78A8",
    "FedAvg": "#F58518",
    "D-SGD (all)": "#54A24B",
    "D-SGD (exponential)": "#B279A2",
    "D-SGD (meshgrid)": "#72B7B2",
    "D-SGD (ring)": "#E45756",
    "D-SGD (star)": "#9D755D",
}
EXPERIMENT_ALIASES = {
    "iid": "iid",
    "noniid": "non_iid_imbalanced",
    "non_iid_imbalanced": "non_iid_imbalanced",
    "alternating": "non_iid_balanced_alternating",
    "non_iid_balanced_alternating": "non_iid_balanced_alternating",
}
EXPERIMENT_DISPLAY = {
    "iid": "IID/shared signal",
    "non_iid_imbalanced": "Non-IID imbalanced",
    "non_iid_balanced_alternating": "Non-IID balanced alternating",
}
EXPERIMENT_ORDER = ["iid", "non_iid_imbalanced", "non_iid_balanced_alternating"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot main.tex diagnostic train/test curves.")
    parser.add_argument("--outputs-root", default="outputs_maintex_hard")
    parser.add_argument("--figures-root", default="figures_maintex_hard/diagnostics")
    return parser.parse_args()


def canonical_experiment(raw_name: str) -> str:
    for prefix in ("maintex_hard_", "maintex_synthetic_"):
        if raw_name.startswith(prefix):
            raw_name = raw_name[len(prefix) :]
            break
    return EXPERIMENT_ALIASES.get(raw_name, raw_name)


def collect_curves(outputs_root: Path) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for run_dir in sorted(outputs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        parts = run_dir.name.split("__")
        if not parts:
            continue
        experiment = canonical_experiment(parts[0])
        attrs: Dict[str, str] = {"experiment": experiment, "run": run_dir.name}
        for part in parts[1:]:
            key, value = part.split("-", 1)
            attrs[key] = value
        method = attrs.get("method", "")
        topology = attrs.get("topology", "")
        attrs["label"] = LABELS.get((method, topology), f"{method}-{topology}")
        for metrics_path in sorted(run_dir.glob("seed_*/metrics_round.csv")):
            seed = int(metrics_path.parent.name.split("_")[-1])
            df = pd.read_csv(metrics_path)
            df["seed"] = seed
            for key, value in attrs.items():
                df[key] = value
            rows.append(df)
    if not rows:
        raise SystemExit(f"No metrics_round.csv files found under {outputs_root}")
    return pd.concat(rows, ignore_index=True)


def summarize(curves: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    metrics = [
        "train_loss",
        "mean_train_acc",
        "personalized_mean_test_acc",
        "personalized_mean_test_loss",
        "mean_global_test_acc",
        "mean_global_test_loss",
        "avg_model_global_test_acc",
        "avg_model_global_test_loss",
    ]
    summary = curves.groupby(["experiment", "label", "round"], as_index=False)[metrics].agg(
        ["mean", "std"]
    )
    summary.columns = [
        "_".join([part for part in col if part]) for col in summary.columns.to_flat_index()
    ]
    summary = summary.rename(
        columns={"experiment_": "experiment", "label_": "label", "round_": "round"}
    )
    summary.to_csv(output_dir / "curve_metrics_summary.csv", index=False)

    tidy_parts = []
    for metric in metrics:
        sub = summary[
            ["experiment", "label", "round", f"{metric}_mean", f"{metric}_std"]
        ].copy()
        sub = sub.rename(columns={f"{metric}_mean": "mean", f"{metric}_std": "std"})
        sub["metric"] = metric
        tidy_parts.append(sub)
    pd.concat(tidy_parts, ignore_index=True).to_csv(
        output_dir / "curve_metrics_tidy.csv", index=False
    )
    return summary


def plot_metric(ax: plt.Axes, data: pd.DataFrame, metric: str, ylabel: str, title: str) -> None:
    for label in ORDER:
        group = data[data["label"] == label]
        if group.empty:
            continue
        x = group["round"].astype(float)
        mean = group[f"{metric}_mean"].astype(float)
        std = group[f"{metric}_std"].fillna(0).astype(float)
        color = COLORS.get(label)
        ax.plot(x, mean, label=label, linewidth=2.2, color=color)
        ax.fill_between(x, mean - std, mean + std, alpha=0.14, color=color)
    ax.set_title(title)
    ax.set_xlabel("Round")
    ax.set_ylabel(ylabel)
    ax.grid(True, linewidth=0.4, alpha=0.35)


def save_iid_four_metric_panel(data: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), sharex=True)
    panels = [
        ("train_loss", "Train Loss", "Train Loss"),
        ("mean_train_acc", "Train Accuracy", "Train Accuracy"),
        ("personalized_mean_test_loss", "Local Test Loss", "Local Test Loss"),
        ("personalized_mean_test_acc", "Local Test Accuracy", "Local Test Accuracy"),
    ]
    for ax, (metric, ylabel, title) in zip(axes.flat, panels):
        plot_metric(ax, data, metric, ylabel, title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), frameon=True)
    fig.suptitle("IID/shared signal: Train and Local Test Metrics", y=0.995)
    fig.tight_layout(rect=(0, 0.11, 1, 0.97))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_three_panel(
    data: pd.DataFrame,
    path: Path,
    display: str,
    panels: List[tuple[str, str, str]],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), sharex=True)
    for ax, (metric, ylabel, suffix) in zip(axes, panels):
        plot_metric(ax, data, metric, ylabel, f"{display}: {suffix}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), frameon=True)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_test_modes_panel(data: pd.DataFrame, path: Path, display: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.2), sharex=True)
    panels = [
        ("personalized_mean_test_acc", "Accuracy", "Local model on own test set"),
        ("mean_global_test_acc", "Accuracy", "Local model on global test set"),
        ("avg_model_global_test_acc", "Accuracy", "Averaged model on global test set"),
        ("personalized_mean_test_loss", "Loss", "Local model on own test set"),
        ("mean_global_test_loss", "Loss", "Local model on global test set"),
        ("avg_model_global_test_loss", "Loss", "Averaged model on global test set"),
    ]
    for ax, (metric, ylabel, title) in zip(axes.flat, panels):
        plot_metric(ax, data, metric, ylabel, f"{display}: {title}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), frameon=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.figures_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    curves = collect_curves(Path(args.outputs_root))
    summary = summarize(curves, output_dir)

    artifacts: List[str] = []
    for experiment in EXPERIMENT_ORDER:
        data = summary[summary["experiment"] == experiment].copy()
        if data.empty:
            continue
        display = EXPERIMENT_DISPLAY[experiment]
        main_path = output_dir / f"{experiment}_train_local_test_curves.png"
        save_three_panel(
            data,
            main_path,
            display,
            [
                ("mean_train_acc", "Train Accuracy", "Train Accuracy"),
                ("personalized_mean_test_acc", "Local Test Accuracy", "Local Test Accuracy"),
                ("personalized_mean_test_loss", "Local Test Loss", "Local Test Loss"),
            ],
        )
        artifacts.append(str(main_path))

        if experiment == "iid":
            iid_four_metric_path = output_dir / "iid_train_loss_acc_test_loss_acc.png"
            save_iid_four_metric_panel(data, iid_four_metric_path)
            artifacts.append(str(iid_four_metric_path))
            iid_summary = data[
                [
                    "label",
                    "round",
                    "train_loss_mean",
                    "train_loss_std",
                    "mean_train_acc_mean",
                    "mean_train_acc_std",
                    "personalized_mean_test_loss_mean",
                    "personalized_mean_test_loss_std",
                    "personalized_mean_test_acc_mean",
                    "personalized_mean_test_acc_std",
                ]
            ].copy()
            iid_summary.to_csv(output_dir / "iid_train_test_four_metrics.csv", index=False)

        supp_path = output_dir / f"{experiment}_global_supplement_curves.png"
        save_three_panel(
            data,
            supp_path,
            display,
            [
                ("mean_global_test_acc", "Mean Global Test Accuracy", "Local Model on Global Test Acc"),
                ("mean_global_test_loss", "Mean Global Test Loss", "Local Model on Global Test Loss"),
                ("avg_model_global_test_acc", "Averaged-Model Test Accuracy", "Averaged Model Test Acc"),
            ],
        )
        artifacts.append(str(supp_path))

        modes_path = output_dir / f"{experiment}_test_modes_acc_loss_curves.png"
        save_test_modes_panel(data, modes_path, display)
        artifacts.append(str(modes_path))

    (output_dir / "generated_diagnostics.json").write_text(
        json.dumps({"artifacts": artifacts}, indent=2) + "\n"
    )
    for artifact in artifacts:
        print(artifact)


if __name__ == "__main__":
    main()
