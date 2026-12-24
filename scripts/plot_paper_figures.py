from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dsgd_research.reporting import (
    RunRecord,
    combine_client_metrics,
    combine_round_curves,
    filter_records,
    final_metrics_dataframe,
    scan_runs,
)
from dsgd_research.utils import ensure_dir, resolve_project_path


sns.set_theme(style="whitegrid", context="talk")

SIGNAL_LAYOUT_DISPLAY = {
    "paper_noniid": "Non-IID imbalanced",
    "non_iid_imbalanced": "Non-IID imbalanced",
    "non_iid_clustered_imbalanced": "Non-IID imbalanced",
    "alternating": "Non-IID balanced alternating",
    "balanced_alternating": "Non-IID balanced alternating",
    "non_iid_balanced_alternating": "Non-IID balanced alternating",
    "clustered": "IID/shared signal",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the paper's main figures and tables.")
    parser.add_argument("--outputs-root", help="Root directory that contains experiment outputs.")
    parser.add_argument("--figures-root", help="Directory where plots and tables will be written.")
    parser.add_argument(
        "--figures",
        nargs="+",
        type=str.lower, choices=["f1", "f2", "f3", "t1", "f4", "f5"],
        help="Subset of figure ids to generate.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional JSON manifest that maps figure ids to explicit experiment roots.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Plot only smoke runs. Defaults to outputs_demo and figures_demo.",
    )
    args = parser.parse_args()
    if args.demo and args.manifest:
        parser.error("Use --manifest for paper runs only.")
    if args.demo and args.figures and set(args.figures) - {"f1", "f2", "f3"}:
        parser.error("The demo supports only f1, f2 and f3.")
    args.outputs_root = args.outputs_root or ("outputs_demo" if args.demo else "outputs")
    args.figures_root = args.figures_root or ("figures_demo" if args.demo else "figures")
    return args


def load_manifest(path: Optional[str]) -> Dict[str, List[str]]:
    if path is None:
        return {}
    manifest_path = resolve_project_path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not manifest:
        raise SystemExit("Expected a nonempty JSON object mapping figure IDs to experiment paths.")
    for key, roots in manifest.items():
        if key not in {"f1", "f2", "f3", "t1", "f4", "f5"}:
            raise SystemExit(f"Unknown figure ID {key} in {path}")
        if not isinstance(roots, list) or not roots or not all(isinstance(root, str) and root for root in roots):
            raise SystemExit(f"Expected a nonempty list of paths for {key} in {path}")
    return manifest


def label_for_legend(record: RunRecord) -> str:
    if record.method == "local":
        return "Local"
    if record.method == "fedavg":
        return "FedAvg"
    if record.method == "similarity_dsgd":
        ref = record.similarity_reference or "sparse"
        return f"Similarity-aware ({ref})"
    return f"D-SGD ({record.topology})"


def short_label(record: RunRecord) -> str:
    if record.method == "similarity_dsgd":
        return "similarity-aware"
    if record.method == "fedavg":
        return "fedavg"
    if record.method == "local":
        return "local"
    return record.topology


def is_smoke_run(record: RunRecord) -> bool:
    return any(
        name.lower().startswith(("smoke", "demo"))
        for name in (record.experiment_name, record.experiment_root.name)
    )


def get_figure_records(
    records: List[RunRecord],
    manifest: Dict[str, List[str]],
    figure_id: str,
    default_prefixes: List[str],
    **kwargs,
) -> List[RunRecord]:
    roots = manifest.get(figure_id)
    selected = filter_records(records, roots=roots, prefixes=None if roots else default_prefixes or None, **kwargs)
    if roots:
        present = {run.experiment_root.resolve() for run in selected}
        missing = [root for root in roots if resolve_project_path(root).resolve() not in present]
        if missing:
            raise SystemExit(f"{figure_id} has missing or incompatible runs in {', '.join(missing)}")
    return selected


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _metric_column(df: pd.DataFrame, preferred: str, fallback: str) -> str:
    return preferred if preferred in df.columns else fallback


def _final_metric(record: RunRecord, preferred: str, fallback: str) -> float:
    row = record.final_row
    return float(row[preferred] if preferred in row else row[fallback])


def plot_f1(records: List[RunRecord], output_dir: Path) -> Optional[Path]:
    curve_df = combine_round_curves(records, label_for_legend)
    if curve_df.empty:
        return None
    stats = (
        curve_df.groupby(["plot_label", "round"])["train_loss"]
        .agg(["mean", "std"])
        .reset_index()
        .fillna(0.0)
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    for label, group in stats.groupby("plot_label"):
        ax.plot(group["round"], group["mean"], linewidth=2.5, label=label)
        ax.fill_between(group["round"], group["mean"] - group["std"], group["mean"] + group["std"], alpha=0.18)
    ax.set_title("F1: Synthetic Train Loss vs Iteration")
    ax.set_xlabel("Round")
    ax.set_ylabel("Mean Train Loss")
    ax.legend(frameon=True)
    path = output_dir / "f1_synthetic_train_loss.png"
    save_figure(fig, path)
    stats.to_csv(output_dir / "f1_synthetic_train_loss.csv", index=False)
    return path


def plot_f2(records: List[RunRecord], output_dir: Path) -> Optional[Path]:
    client_df = combine_client_metrics(records, label_for_legend)
    if client_df.empty or not {"chi_hat", "chi_topo"}.intersection(client_df.columns):
        return None
    client_df = client_df.copy()
    if "personalized_test_acc" in client_df.columns:
        test_acc_col = "personalized_test_acc"
        ylabel = "Local Test Error"
    else:
        test_acc_col = _metric_column(client_df, "global_test_acc", "test_acc")
        ylabel = "Global Test Error"
    x_col = "chi_topo" if "chi_topo" in client_df.columns else "chi_hat"
    client_df["test_error"] = 1.0 - client_df[test_acc_col]
    hue = "signal_layout" if client_df["signal_layout"].nunique() > 1 else "plot_label"
    if hue == "signal_layout":
        client_df["signal_layout_label"] = (
            client_df["signal_layout"].map(SIGNAL_LAYOUT_DISPLAY).fillna(client_df["signal_layout"])
        )
        hue = "signal_layout_label"
    fig, ax = plt.subplots(figsize=(8.5, 6))
    sns.scatterplot(data=client_df, x=x_col, y="test_error", hue=hue, s=70, alpha=0.8, ax=ax)
    ax.set_title("F2: Synthetic Local Test Error vs $\\chi_k^{topo}$")
    ax.set_xlabel("$\\chi_k^{topo}$")
    ax.set_ylabel(ylabel)
    path = output_dir / "f2_synthetic_chi_scatter.png"
    save_figure(fig, path)
    client_df.to_csv(output_dir / "f2_synthetic_chi_scatter.csv", index=False)
    return path


def plot_f3(records: List[RunRecord], output_dir: Path) -> Optional[Path]:
    summary = final_metrics_dataframe(records)
    if summary.empty or "fedavg_gap_l2" not in summary.columns:
        return None
    stats = (
        summary.groupby(["topology", "spectral_gap"])["fedavg_gap_l2"]
        .agg(["mean", "std"])
        .reset_index()
        .fillna(0.0)
        .sort_values("spectral_gap")
    )
    if stats.empty:
        return None
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.errorbar(
        stats["spectral_gap"],
        stats["mean"],
        yerr=stats["std"],
        fmt="o",
        capsize=4,
        linewidth=2,
        markersize=8,
    )
    for _, row in stats.iterrows():
        ax.annotate(row["topology"], (row["spectral_gap"], row["mean"]), textcoords="offset points", xytext=(5, 5), fontsize=10)
    ax.set_title("F3: Gap to FedAvg vs Spectral Gap")
    ax.set_xlabel("Spectral Gap $1-\\lambda_2$")
    ax.set_ylabel("Final $\\ell_2$ Gap to FedAvg")
    path = output_dir / "f3_gap_to_fedavg_vs_spectral_gap.png"
    save_figure(fig, path)
    stats.to_csv(output_dir / "f3_gap_to_fedavg_vs_spectral_gap.csv", index=False)
    return path


def _format_mean_std(mean: float, std: float) -> str:
    return f"{mean:.4f} +/- {std:.4f}"


def _dataset_partition_label(row: pd.Series) -> str:
    if row["dataset_name"] == "digits5":
        return "digits5\nfeature-skew"
    if row["partition"] == "dirichlet" and pd.notna(row.get("dirichlet_alpha")):
        return f"{row['dataset_name']}\ndirichlet alpha={row['dirichlet_alpha']}"
    if row["partition"] == "pathological" and pd.notna(row.get("classes_per_client")):
        return f"{row['dataset_name']}\npathological cpc={int(row['classes_per_client'])}"
    return f"{row['dataset_name']}\n{row['partition']}"


def plot_t1(records: List[RunRecord], output_dir: Path) -> Optional[Path]:
    summary = final_metrics_dataframe(records)
    if summary.empty:
        return None
    mean_acc_col = _metric_column(summary, "mean_global_test_acc", "mean_test_acc")
    worst_acc_col = _metric_column(summary, "worst_global_test_acc", "worst_client_acc")
    std_acc_col = _metric_column(summary, "global_client_acc_std", "client_acc_std")
    summary["dataset_partition"] = summary.apply(_dataset_partition_label, axis=1)
    summary["method_label"] = summary.apply(
        lambda row: "Similarity-aware"
        if row["method"] == "similarity_dsgd"
        else ("FedAvg" if row["method"] == "fedavg" else ("Local" if row["method"] == "local" else f"D-SGD ({row['topology']})")),
        axis=1,
    )
    grouped = (
        summary.groupby(["dataset_partition", "method_label"])
        .agg(
            mean_test_acc_mean=(mean_acc_col, "mean"),
            mean_test_acc_std=(mean_acc_col, "std"),
            worst_client_acc_mean=(worst_acc_col, "mean"),
            worst_client_acc_std=(worst_acc_col, "std"),
            client_acc_std_mean=(std_acc_col, "mean"),
            client_acc_std_std=(std_acc_col, "std"),
        )
        .reset_index()
        .fillna(0.0)
    )
    grouped["Mean Global Test Acc"] = grouped.apply(lambda row: _format_mean_std(row["mean_test_acc_mean"], row["mean_test_acc_std"]), axis=1)
    grouped["Worst Global Acc"] = grouped.apply(lambda row: _format_mean_std(row["worst_client_acc_mean"], row["worst_client_acc_std"]), axis=1)
    grouped["Global Acc Std"] = grouped.apply(lambda row: _format_mean_std(row["client_acc_std_mean"], row["client_acc_std_std"]), axis=1)
    table_df = grouped[["dataset_partition", "method_label", "Mean Global Test Acc", "Worst Global Acc", "Global Acc Std"]]
    csv_path = output_dir / "t1_empirical_summary.csv"
    table_df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(13, max(4, 0.6 * len(table_df) + 1.5)))
    ax.axis("off")
    table = ax.table(
        cellText=table_df.values,
        colLabels=["Dataset", "Method", "Mean Global Test Acc", "Worst Global Acc", "Global Acc Std"],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.1, 1.5)
    ax.set_title("T1: Empirical Main Results (Global Test)", pad=16)
    path = output_dir / "t1_empirical_summary.png"
    save_figure(fig, path)
    return path


def plot_f4(records: List[RunRecord], output_dir: Path) -> Optional[Path]:
    client_df = combine_client_metrics(records, label_for_legend)
    if client_df.empty or "chi_hat" not in client_df.columns:
        return None
    test_acc_col = _metric_column(client_df, "global_test_acc", "test_acc")
    fig, ax = plt.subplots(figsize=(8.5, 6))
    sns.scatterplot(data=client_df, x="chi_hat", y=test_acc_col, hue="domain", s=75, alpha=0.85, ax=ax)
    ax.set_title("F4: Digits-5 Client Accuracy vs $\\hat{\\chi}_k$")
    ax.set_xlabel("$\\hat{\\chi}_k$")
    ax.set_ylabel("Global Test Accuracy")
    path = output_dir / "f4_digits5_chi_scatter.png"
    save_figure(fig, path)
    client_df.to_csv(output_dir / "f4_digits5_chi_scatter.csv", index=False)
    return path


def _select_baseline_for_similarity(target: RunRecord, candidates: List[RunRecord]) -> Optional[RunRecord]:
    for record in candidates:
        if (
            record.dataset_name == target.dataset_name
            and record.partition == target.partition
            and record.method == "dsgd"
            and record.topology == target.similarity_reference
        ):
            return record
    return None


def plot_f5(similarity_records: List[RunRecord], all_records: List[RunRecord], output_dir: Path) -> Optional[Path]:
    if not similarity_records:
        return None
    grouped_similarity: Dict[Path, List[RunRecord]] = {}
    for record in similarity_records:
        grouped_similarity.setdefault(record.experiment_root, []).append(record)
    grouped_candidates: Dict[Path, List[RunRecord]] = {}
    for record in all_records:
        grouped_candidates.setdefault(record.experiment_root, []).append(record)

    representative_candidates = [records[0] for records in grouped_candidates.values()]
    comparison_rows = []
    for group in grouped_similarity.values():
        similarity_run = group[0]
        baseline = _select_baseline_for_similarity(similarity_run, representative_candidates)
        if baseline is None:
            print(
                f"Skipping {similarity_run.experiment_name} because its "
                f"{similarity_run.similarity_reference} baseline is missing.",
                file=sys.stderr,
            )
            continue
        similarity_value = float(np.mean([_final_metric(run, "mean_global_test_acc", "mean_test_acc") for run in group]))
        baseline_group = grouped_candidates.get(baseline.experiment_root, [baseline])
        baseline_value = float(np.mean([_final_metric(run, "mean_global_test_acc", "mean_test_acc") for run in baseline_group]))
        comparison_rows.append(
            {
                "dataset_name": similarity_run.dataset_name,
                "group": f"Similarity-aware ({similarity_run.similarity_reference or 'sparse'})",
                "mean_global_test_acc": similarity_value,
                "mean_test_acc": similarity_value,
            }
        )
        comparison_rows.append(
            {
                "dataset_name": similarity_run.dataset_name,
                "group": f"Baseline sparse ({baseline.topology})",
                "mean_global_test_acc": baseline_value,
                "mean_test_acc": baseline_value,
            }
        )
    if not comparison_rows:
        return None

    compare_df = pd.DataFrame(comparison_rows)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=compare_df, x="dataset_name", y="mean_global_test_acc", hue="group", ax=ax)
    ax.set_title("F5: Similarity-aware vs Sparse Mismatch Graphs")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Final Mean Global Test Accuracy")
    ax.legend(frameon=True)
    path = output_dir / "f5_similarity_aware_comparison.png"
    save_figure(fig, path)
    compare_df.to_csv(output_dir / "f5_similarity_aware_comparison.csv", index=False)
    return path


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.manifest)
    defaults = ["f1", "f2", "f3"] if args.demo else ["f1", "f2", "f3", "t1", "f4", "f5"]
    figure_ids = args.figures or list(manifest) or defaults
    if manifest and set(figure_ids) - manifest.keys():
        raise SystemExit("The manifest must include every requested figure.")
    runs = [run for run in scan_runs(args.outputs_root) if is_smoke_run(run) == args.demo]
    if not runs:
        mode = "smoke" if args.demo else "non-smoke"
        raise SystemExit(f"No {mode} runs found under {resolve_project_path(args.outputs_root)}")
    output_dir = ensure_dir(resolve_project_path(args.figures_root))
    generated: Dict[str, str] = {}

    if "f1" in figure_ids:
        f1_records = get_figure_records(
            runs,
            manifest,
            "f1",
            [] if args.demo else ["s1_", "maintex_synthetic_iid", "maintex_hard_iid"],
            dataset_names=["synthetic"],
        )
        path = plot_f1(f1_records, output_dir)
        if path is not None:
            generated["f1"] = str(path)

    if "f2" in figure_ids:
        f2_records = get_figure_records(
            runs,
            manifest,
            "f2",
            [] if args.demo else [
                "s2_",
                "maintex_synthetic_non_iid_imbalanced",
                "maintex_synthetic_non_iid_balanced_alternating",
                "maintex_synthetic_noniid",
                "maintex_synthetic_alternating",
                "maintex_hard_non_iid_imbalanced",
                "maintex_hard_non_iid_balanced_alternating",
                "maintex_hard_noniid",
                "maintex_hard_alternating",
            ],
            dataset_names=["synthetic"],
            methods=["dsgd", "similarity_dsgd"],
        )
        path = plot_f2(f2_records, output_dir)
        if path is not None:
            generated["f2"] = str(path)

    if "f3" in figure_ids:
        f3_records = get_figure_records(
            runs,
            manifest,
            "f3",
            [] if args.demo else ["s3_", "maintex_synthetic_", "maintex_hard_"],
            dataset_names=["synthetic"],
            methods=["dsgd", "similarity_dsgd"],
        )
        path = plot_f3(f3_records, output_dir)
        if path is not None:
            generated["f3"] = str(path)

    if "t1" in figure_ids:
        t1_records = get_figure_records(runs, manifest, "t1", ["e1", "e2", "e3"], dataset_names=["cifar10", "cifar100", "digits5"])
        path = plot_t1(t1_records, output_dir)
        if path is not None:
            generated["t1"] = str(path)

    if "f4" in figure_ids:
        f4_records = get_figure_records(runs, manifest, "f4", ["e4"], dataset_names=["digits5"])
        path = plot_f4(f4_records, output_dir)
        if path is not None:
            generated["f4"] = str(path)

    if "f5" in figure_ids:
        f5_records = get_figure_records(runs, manifest, "f5", ["e1_", "e4_", "e5_"])
        path = plot_f5(filter_records(f5_records, methods=["similarity_dsgd"]), f5_records, output_dir)
        if path is not None:
            generated["f5"] = str(path)

    for figure_id in figure_ids:
        if figure_id not in generated:
            print(f"Skipped {figure_id}. No matching runs or required metrics.", file=sys.stderr)
    if not generated:
        raise SystemExit("No matching figures. Check the requested experiments and output root.")
    summary_path = output_dir / "generated_figures.json"
    summary_path.write_text(json.dumps(generated, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"Generated {len(generated)} figure/table artifacts in {output_dir}")
    for key, path in generated.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
