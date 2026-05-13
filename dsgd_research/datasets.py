from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import DatasetConfig
from .partitioning import build_dirichlet_partition, build_pathological_partition, even_partition
from .synthetic import build_synthetic_clients, exact_similarity_matrix
from .utils import resolve_project_path


@dataclass
class ClientData:
    client_id: int
    train_dataset: Dataset
    test_dataset: Dataset
    metadata: Dict
    prototype: torch.Tensor
    train_indices: List[int]
    test_indices: List[int]


@dataclass
class DatasetBundle:
    clients: List[ClientData]
    global_train_dataset: Dataset
    global_test_dataset: Dataset
    num_classes: int
    in_channels: int
    input_shape: Tuple[int, ...]
    loss_name: str
    exact_similarity: torch.Tensor | None


class TransformSubset(Dataset):
    def __init__(self, base_dataset: Dataset, indices: Sequence[int], transform=None):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.transform = transform
        self.targets = [self._label_at(idx) for idx in self.indices]

    def _label_at(self, idx: int) -> int:
        sample = self.base_dataset[idx]
        return int(sample[1])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        x, y = self.base_dataset[self.indices[item]]
        if self.transform is not None:
            x = self.transform(x)
        return x, y


def _class_histogram(labels: Sequence[int]) -> Dict[str, int]:
    return {str(k): int(v) for k, v in Counter(labels).items()}


def _default_cifar_transforms(image_size: int):
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(image_size, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return train_transform, test_transform


def _candidate_cifar_roots(config_path: str, name: str) -> List[Path]:
    base_candidates = [
        resolve_project_path(config_path),
        Path(config_path).expanduser(),
        Path("./data").resolve(),
        Path("/root/d_sgd/data"),
        Path("/root/autodl-pub"),
        Path("/root/autodl-tmp"),
    ]
    dataset_dir_names = {
        "cifar10": ["cifar-10", "cifar10", "CIFAR10"],
        "cifar100": ["cifar-100", "cifar100", "CIFAR100"],
    }[name]
    extracted_dir_name = "cifar-10-batches-py" if name == "cifar10" else "cifar-100-python"
    candidates: List[Path] = []
    for base in base_candidates:
        if base.name == extracted_dir_name:
            candidates.append(base.parent)
        candidates.append(base)
        for dirname in dataset_dir_names:
            candidates.append(base / dirname)
    seen = set()
    unique = []
    for path in candidates:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _has_torchvision_cifar(root: Path, name: str) -> bool:
    if name == "cifar10":
        return (root / "cifar-10-batches-py").exists()
    return (root / "cifar-100-python").exists()


def _nearest_existing_parent(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _is_writable_destination(path: Path) -> bool:
    if "autodl-pub" in path.parts:
        return False
    probe = path if path.exists() else _nearest_existing_parent(path.parent)
    if not probe.exists():
        return False
    try:
        if hasattr(os, "statvfs") and os.statvfs(probe).f_flag & getattr(os, "ST_RDONLY", 1):
            return False
    except OSError:
        return False
    return os.access(probe, os.W_OK)


def _candidate_cifar_download_roots(config_path: str) -> List[Path]:
    candidates = [
        resolve_project_path(config_path),
        Path(config_path).expanduser(),
        Path("./data").resolve(),
        Path("/root/d_sgd/data"),
        Path("/root/autodl-tmp/data"),
    ]
    seen = set()
    unique = []
    for path in candidates:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _resolve_cifar_download_root(config_path: str, name: str) -> Path:
    for root in _candidate_cifar_download_roots(config_path):
        if _is_writable_destination(root):
            return root
    candidates = ", ".join(str(path) for path in _candidate_cifar_download_roots(config_path))
    raise OSError(
        f"{name.upper()} was not found in the configured data roots, and none of the download roots are writable: "
        f"{candidates}. Use --data-path with an existing extracted torchvision CIFAR directory, or a writable path."
    )


def _resolve_cifar_root(config_path: str, name: str) -> Tuple[Path, bool]:
    candidates = _candidate_cifar_roots(config_path, name)
    for root in candidates:
        if _has_torchvision_cifar(root, name):
            return root, False
    return _resolve_cifar_download_root(config_path, name), True


def _digits_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Lambda(lambda x: x if isinstance(x, Image.Image) else Image.fromarray(np.array(x))),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def _targets_for_dataset(ds: Dataset) -> List[int]:
    if hasattr(ds, "targets"):
        targets = ds.targets
        if isinstance(targets, torch.Tensor):
            return targets.cpu().tolist()
        return list(targets)
    if hasattr(ds, "labels"):
        labels = ds.labels
        if isinstance(labels, torch.Tensor):
            return labels.cpu().tolist()
        return list(labels)
    raise ValueError("Dataset has no accessible targets/labels attribute.")


def _compute_prototype(dataset: Dataset, max_samples: int) -> torch.Tensor:
    loader = DataLoader(dataset, batch_size=min(64, max_samples), shuffle=False)
    vectors = []
    total = 0
    for inputs, _ in loader:
        flat = inputs.float().flatten(start_dim=1)
        vectors.append(flat)
        total += flat.shape[0]
        if total >= max_samples:
            break
    prototype = torch.cat(vectors, dim=0)[:max_samples].mean(dim=0)
    return prototype


def _subset_bundle(
    train_dataset: Dataset,
    test_dataset: Dataset,
    train_partition: Dict[int, List[int]],
    test_partition: Dict[int, List[int]],
    prototype_samples: int,
    domain_name: str | None = None,
) -> List[ClientData]:
    clients: List[ClientData] = []
    for client_id in sorted(train_partition):
        train_subset = Subset(train_dataset, train_partition[client_id])
        test_subset = Subset(test_dataset, test_partition[client_id])
        train_labels = [_targets_for_subset_label(train_dataset, idx) for idx in train_partition[client_id]]
        metadata = {
            "domain": domain_name or "default",
            "class_hist": _class_histogram(train_labels),
            "train_size": len(train_partition[client_id]),
            "test_size": len(test_partition[client_id]),
        }
        clients.append(
            ClientData(
                client_id=client_id,
                train_dataset=train_subset,
                test_dataset=test_subset,
                metadata=metadata,
                prototype=_compute_prototype(train_subset, prototype_samples),
                train_indices=list(train_partition[client_id]),
                test_indices=list(test_partition[client_id]),
            )
        )
    return clients


def _targets_for_subset_label(dataset: Dataset, idx: int) -> int:
    sample = dataset[idx]
    return int(sample[1])


def build_dataset_bundle(config: DatasetConfig, seed: int) -> DatasetBundle:
    name = config.name.lower()
    if name == "synthetic":
        clients, mu_bank = build_synthetic_clients(
            num_clients=config.num_clients,
            train_size=config.train_size,
            test_size=config.test_size,
            dimension=config.dimension,
            signal_classes=config.signal_classes,
            signal_norm=config.signal_norm,
            noise_std=config.noise_std,
            signal_layout=config.signal_layout,
        )
        dataset_clients = []
        assignments = []
        for client in clients:
            assignments.append(client.signal_class)
            dataset_clients.append(
                ClientData(
                    client_id=client.client_id,
                    train_dataset=client.train_dataset,
                    test_dataset=client.test_dataset,
                    metadata=client.metadata,
                    prototype=client.mu.clone(),
                    train_indices=list(range(len(client.train_dataset))),
                    test_indices=list(range(len(client.test_dataset))),
                )
            )
        similarity = exact_similarity_matrix(assignments, mu_bank)
        return DatasetBundle(
            clients=dataset_clients,
            global_train_dataset=ConcatDataset([client.train_dataset for client in dataset_clients]),
            global_test_dataset=ConcatDataset([client.test_dataset for client in dataset_clients]),
            num_classes=1,
            in_channels=2,
            input_shape=(2, config.dimension),
            loss_name="bce",
            exact_similarity=similarity,
        )

    if name in {"cifar10", "cifar100"}:
        root, should_download = _resolve_cifar_root(config.path, name)
        train_transform, test_transform = _default_cifar_transforms(config.image_size)
        dataset_cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
        raw_train = dataset_cls(root=root, train=True, download=should_download)
        raw_test = dataset_cls(root=root, train=False, download=should_download)
        train_dataset = TransformSubset(raw_train, range(len(raw_train)), transform=train_transform)
        test_dataset = TransformSubset(raw_test, range(len(raw_test)), transform=test_transform)
        train_labels = _targets_for_dataset(raw_train)
        test_labels = _targets_for_dataset(raw_test)
        if config.partition == "pathological":
            train_partition = build_pathological_partition(
                train_labels,
                num_clients=config.num_clients,
                classes_per_client=config.classes_per_client,
                seed=seed,
            )
            test_partition = build_pathological_partition(
                test_labels,
                num_clients=config.num_clients,
                classes_per_client=config.classes_per_client,
                seed=seed + 1,
            )
        elif config.partition == "dirichlet":
            train_partition = build_dirichlet_partition(
                train_labels,
                num_clients=config.num_clients,
                alpha=config.dirichlet_alpha,
                seed=seed,
            )
            test_partition = build_dirichlet_partition(
                test_labels,
                num_clients=config.num_clients,
                alpha=config.dirichlet_alpha,
                seed=seed + 1,
            )
        else:
            raise ValueError(f"Unsupported partition for {name}: {config.partition}")
        clients = _subset_bundle(
            train_dataset,
            test_dataset,
            train_partition,
            test_partition,
            config.prototype_samples,
        )
        return DatasetBundle(
            clients=clients,
            global_train_dataset=train_dataset,
            global_test_dataset=test_dataset,
            num_classes=10 if name == "cifar10" else 100,
            in_channels=3,
            input_shape=(3, config.image_size, config.image_size),
            loss_name="ce",
            exact_similarity=None,
        )

    if name == "digits5":
        return _build_digits5_bundle(config, seed)

    raise ValueError(f"Unsupported dataset: {config.name}")


def _build_digits5_bundle(config: DatasetConfig, seed: int) -> DatasetBundle:
    root = resolve_project_path(config.path) / "digits5"
    if config.num_clients != len(config.digits5_domains) * config.clients_per_domain:
        raise ValueError("num_clients must equal len(digits5_domains) * clients_per_domain.")

    transform = _digits_transform(config.image_size)
    clients: List[ClientData] = []
    global_train_parts: List[Dataset] = []
    global_test_parts: List[Dataset] = []
    next_client_id = 0
    for domain in config.digits5_domains:
        train_dataset, test_dataset = _load_digits_domain(domain, root, transform)
        global_train_parts.append(train_dataset)
        global_test_parts.append(test_dataset)
        train_partition = even_partition(range(len(train_dataset)), config.clients_per_domain)
        test_partition = even_partition(range(len(test_dataset)), config.clients_per_domain)
        domain_clients = _subset_bundle(
            train_dataset,
            test_dataset,
            train_partition,
            test_partition,
            config.prototype_samples,
            domain_name=domain,
        )
        for client in domain_clients:
            client.client_id = next_client_id
            next_client_id += 1
            clients.append(client)
    return DatasetBundle(
        clients=clients,
        global_train_dataset=ConcatDataset(global_train_parts),
        global_test_dataset=ConcatDataset(global_test_parts),
        num_classes=10,
        in_channels=3,
        input_shape=(3, config.image_size, config.image_size),
        loss_name="ce",
        exact_similarity=None,
    )


def _load_digits_domain(domain: str, root: Path, transform):
    domain = domain.lower()
    if domain == "mnist":
        train = datasets.MNIST(root=root, train=True, download=True, transform=transform)
        test = datasets.MNIST(root=root, train=False, download=True, transform=transform)
        return train, test
    if domain == "usps":
        train = datasets.USPS(root=root, train=True, download=True, transform=transform)
        test = datasets.USPS(root=root, train=False, download=True, transform=transform)
        return train, test
    if domain == "svhn":
        train = datasets.SVHN(root=root, split="train", download=True, transform=transform)
        test = datasets.SVHN(root=root, split="test", download=True, transform=transform)
        return train, test
    image_folder_root = root / domain
    train_folder = image_folder_root / "train"
    test_folder = image_folder_root / "test"
    if train_folder.exists() and test_folder.exists():
        train = datasets.ImageFolder(train_folder, transform=transform)
        test = datasets.ImageFolder(test_folder, transform=transform)
        return train, test
    raise FileNotFoundError(
        f"Digits-5 domain '{domain}' not found. Expected torchvision-supported domain or "
        f"ImageFolder data under {image_folder_root}."
    )
