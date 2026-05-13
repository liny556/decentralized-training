from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from .utils import resolve_project_path


@dataclass
class RunRecord:
    experiment_root: Path
    seed_dir: Path
    experiment_name: str
    seed: int
    method: str
    dataset_name: str
    partition: str
    topology: str
    similarity_reference: Optional[str]
    lambda2: float
    spectral_gap: float
    signal_layout: Optional[str]
    round_df: pd.DataFrame
    client_df: pd.DataFrame
    config: Dict[str, Any]

    @property
    def final_row(self) -> Dict[str, Any]:
        row = self.round_df.iloc[-1].to_dict()
        dataset_cfg = self.config.get("dataset", {})
        row.setdefault("mean_global_test_acc", row.get("mean_test_acc"))
        row.setdefault("worst_global_test_acc", row.get("worst_client_acc"))
        row.setdefault("global_client_acc_std", row.get("client_acc_std"))
        row.setdefault("mean_global_test_loss", row.get("mean_test_loss"))
        row.update(
            {
                "experiment_name": self.experiment_name,
                "seed": self.seed,
                "method": self.method,
                "dataset_name": self.dataset_name,
                "partition": self.partition,
                "topology": self.topology,
                "lambda2": self.lambda2,
                "spectral_gap": self.spectral_gap,
                "signal_layout": self.signal_layout,
                "similarity_reference": self.similarity_reference,
                "dirichlet_alpha": dataset_cfg.get("dirichlet_alpha"),
                "classes_per_client": dataset_cfg.get("classes_per_client"),
            }
        )
        return row


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def scan_runs(outputs_root: str | Path = "outputs") -> List[RunRecord]:
    root = resolve_project_path(str(outputs_root))
    records: List[RunRecord] = []
    if not root.exists():
        return records
    for experiment_root in sorted(path for path in root.iterdir() if path.is_dir()):
        for seed_dir in sorted(path for path in experiment_root.glob("seed_*") if path.is_dir()):
            run_config_path = seed_dir / "run_config.json"
            rounds_path = seed_dir / "metrics_round.csv"
            clients_path = seed_dir / "metrics_client_final.csv"
            if not (run_config_path.exists() and rounds_path.exists() and clients_path.exists()):
                continue
            config = load_json(run_config_path)
            round_df = pd.read_csv(rounds_path)
            client_df = pd.read_csv(clients_path)
            dataset_cfg = config.get("dataset", {})
            topology_cfg = config.get("topology", {})
            records.append(
                RunRecord(
                    experiment_root=experiment_root,
                    seed_dir=seed_dir,
                    experiment_name=config.get("experiment_name", experiment_root.name),
                    seed=int(config.get("seed", seed_dir.name.replace("seed_", ""))),
                    method=config.get("method", "unknown"),
                    dataset_name=str(dataset_cfg.get("name", "unknown")).lower(),
                    partition=str(dataset_cfg.get("partition", "default")).lower(),
                    topology=str(topology_cfg.get("name", "unknown")).lower(),
                    similarity_reference=topology_cfg.get("similarity_reference"),
                    lambda2=float(topology_cfg.get("lambda2", 0.0)),
                    spectral_gap=float(topology_cfg.get("spectral_gap", 0.0)),
                    signal_layout=dataset_cfg.get("signal_layout"),
                    round_df=round_df,
                    client_df=client_df,
                    config=config,
                )
            )
    return records


def final_metrics_dataframe(records: Iterable[RunRecord]) -> pd.DataFrame:
    rows = [record.final_row for record in records]
    return pd.DataFrame(rows)


def resolve_roots(root_specs: Optional[Iterable[str]]) -> Optional[List[Path]]:
    if root_specs is None:
        return None
    return [resolve_project_path(spec) for spec in root_specs]


def filter_records(
    records: Iterable[RunRecord],
    roots: Optional[Iterable[str]] = None,
    prefixes: Optional[Iterable[str]] = None,
    dataset_names: Optional[Iterable[str]] = None,
    methods: Optional[Iterable[str]] = None,
) -> List[RunRecord]:
    selected = list(records)
    resolved_roots = resolve_roots(roots)
    if resolved_roots is not None:
        allowed = {path.resolve() for path in resolved_roots}
        selected = [record for record in selected if record.experiment_root.resolve() in allowed]
    if prefixes is not None:
        lowered = tuple(prefix.lower() for prefix in prefixes)
        selected = [record for record in selected if record.experiment_name.lower().startswith(lowered)]
    if dataset_names is not None:
        allowed = {name.lower() for name in dataset_names}
        selected = [record for record in selected if record.dataset_name in allowed]
    if methods is not None:
        allowed = {method.lower() for method in methods}
        selected = [record for record in selected if record.method.lower() in allowed]
    return selected


def combine_round_curves(records: Iterable[RunRecord], label_fn) -> pd.DataFrame:
    frames = []
    for record in records:
        df = record.round_df.copy()
        df["plot_label"] = label_fn(record)
        df["seed"] = record.seed
        df["experiment_name"] = record.experiment_name
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def combine_client_metrics(records: Iterable[RunRecord], label_fn) -> pd.DataFrame:
    frames = []
    for record in records:
        df = record.client_df.copy()
        df["plot_label"] = label_fn(record)
        df["seed"] = record.seed
        df["experiment_name"] = record.experiment_name
        df["dataset_name"] = record.dataset_name
        df["partition"] = record.partition
        df["signal_layout"] = record.signal_layout
        df["topology"] = record.topology
        df["method"] = record.method
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    if "global_test_acc" not in combined.columns and "test_acc" in combined.columns:
        combined["global_test_acc"] = combined["test_acc"]
    if "global_test_loss" not in combined.columns and "test_loss" in combined.columns:
        combined["global_test_loss"] = combined["test_loss"]
    return combined
