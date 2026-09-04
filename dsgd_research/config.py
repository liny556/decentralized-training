from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class DatasetConfig:
    name: str
    path: str = "./data"
    num_clients: int = 25
    partition: str = "pathological"
    classes_per_client: int = 2
    dirichlet_alpha: float = 0.3
    test_size: int = 512
    train_size: int = 128
    dimension: int = 4096
    width: int = 2048
    signal_classes: int = 4
    signal_norm: float = 8.0
    noise_std: float = 1.0
    clients_per_domain: int = 5
    image_size: int = 32
    digits5_domains: List[str] = field(
        default_factory=lambda: ["mnist", "usps", "svhn", "mnist_m", "synthdigits"]
    )
    digits5_train_fraction: float = 0.1
    digits5_train_samples_per_domain: Optional[int] = None
    digits5_train_subset: str = "head"
    digits5_balance_train: bool = True
    digits5_balance_test: bool = True
    digits5_max_test_samples_per_domain: Optional[int] = None
    cache_transforms: bool = False
    signal_layout: str = "clustered"
    normalize: bool = True
    augment: bool = True
    coupled_test_partition: bool = False
    similarity_source: str = "input_prototype"
    client_order: str = "identity"
    prototype_samples: int = 256


@dataclass
class ModelConfig:
    name: str = "resnet18"
    num_classes: int = 10
    hidden_channels: int = 64
    width: int = 2048
    init_std: float = 0.01


@dataclass
class TrainingConfig:
    rounds: int = 300
    local_epochs: int = 1
    batch_size: int = 64
    optimizer: str = "sgd"
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    scheduler: str = "cosine"
    step_milestones: List[int] = field(default_factory=list)
    gamma: float = 0.1
    eval_every: int = 1
    eval_rounds: List[int] = field(default_factory=list)
    communication_interval: int = 1
    dsgd_update_order: str = "gradient_then_mix"
    full_participation: bool = True
    track_all_topology_reference: bool = True
    num_workers: int = 0
    pin_memory: bool = False
    deterministic: bool = True


@dataclass
class TopologyConfig:
    name: str = "all"
    similarity_reference: str = "ring"
    similarity_knn: Optional[int] = None
    chi_horizon: Optional[int] = None


@dataclass
class LoggingConfig:
    output_root: str = "./outputs"
    save_topology: bool = True
    save_splits: bool = True
    save_best_metrics: bool = True
    show_progress: bool = True
    print_metrics: bool = True


@dataclass
class ExperimentConfig:
    experiment_name: str
    seed: int = 777
    device: str = "auto"
    method: str = "dsgd"
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "seed": self.seed,
            "device": self.device,
            "method": self.method,
            "dataset": self.dataset.__dict__,
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "topology": self.topology.__dict__,
            "logging": self.logging.__dict__,
        }


def _coerce_dataclass(dataclass_type, payload: Dict[str, Any]):
    values = {}
    for item in fields(dataclass_type):
        if item.default is not MISSING:
            values[item.name] = deepcopy(item.default)
        elif item.default_factory is not MISSING:  # type: ignore[attr-defined]
            values[item.name] = item.default_factory()  # type: ignore[misc]
    values.update(payload or {})
    return dataclass_type(**values)


def load_config(path: str) -> ExperimentConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = ExperimentConfig(
        experiment_name=raw["experiment_name"],
        seed=raw.get("seed", 777),
        device=raw.get("device", "auto"),
        method=raw.get("method", "dsgd"),
        dataset=_coerce_dataclass(DatasetConfig, raw.get("dataset", {})),
        model=_coerce_dataclass(ModelConfig, raw.get("model", {})),
        training=_coerce_dataclass(TrainingConfig, raw.get("training", {})),
        topology=_coerce_dataclass(TopologyConfig, raw.get("topology", {})),
        logging=_coerce_dataclass(LoggingConfig, raw.get("logging", {})),
    )
    return cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run decentralized FL theory experiments.")
    parser.add_argument("--config", required=True, help="Path to a JSON config file.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--method", type=str, default=None, help="Optional method override.")
    parser.add_argument("--topology", type=str, default=None, help="Optional topology override.")
    parser.add_argument("--rounds", type=int, default=None, help="Optional training rounds override.")
    parser.add_argument("--lr", type=float, default=None, help="Optional learning-rate override.")
    parser.add_argument("--output-root", type=str, default=None, help="Optional output root override.")
    parser.add_argument("--data-path", type=str, default=None, help="Optional dataset root override.")
    return parser.parse_args()


def apply_overrides(config: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    if args.seed is not None:
        config.seed = args.seed
    if args.method is not None:
        config.method = args.method
    if args.topology is not None:
        config.topology.name = args.topology
    if args.rounds is not None:
        config.training.rounds = args.rounds
    if args.lr is not None:
        config.training.lr = args.lr
    if args.output_root is not None:
        config.logging.output_root = args.output_root
    if args.data_path is not None:
        config.dataset.path = args.data_path
    return config
