from __future__ import annotations

import os
import pickle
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
from .partitioning import (
    build_coupled_dirichlet_partitions,
    build_dirichlet_partition,
    build_pathological_partition,
    even_partition,
)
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


class PickledDigitsDataset(Dataset):
    """In-memory reader for the preprocessed Digits-5 files released with FedBN."""

    def __init__(self, files: Sequence[Path], transform=None) -> None:
        image_parts = []
        label_parts = []
        for path in files:
            with path.open("rb") as handle:
                images, labels = pickle.load(handle)
            image_parts.append(np.asarray(images))
            label_parts.append(np.asarray(labels).reshape(-1))
        if not image_parts:
            raise ValueError("At least one Digits-5 pickle file is required.")
        self.images = np.concatenate(image_parts, axis=0)
        self.targets = np.concatenate(label_parts, axis=0).astype(np.int64)
        self.labels = self.targets
        self.transform = transform

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, idx: int):
        image = self.images[idx]
        if image.ndim == 2:
            image = Image.fromarray(image.astype(np.uint8))
        elif image.ndim == 3 and image.shape[-1] == 1:
            image = Image.fromarray(image[..., 0].astype(np.uint8))
        elif image.ndim == 3 and image.shape[-1] == 3:
            image = Image.fromarray(image.astype(np.uint8))
        else:
            raise ValueError(f"Unsupported Digits-5 image shape: {image.shape}")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.targets[idx])


class MaterializedDataset(Dataset):
    """Cache deterministic transforms for repeatedly evaluated small datasets."""

    def __init__(self, dataset: Dataset) -> None:
        samples = [dataset[index] for index in range(len(dataset))]
        if not samples:
            raise ValueError("Cannot materialize an empty dataset.")
        self.inputs = torch.stack([sample[0] for sample in samples], dim=0)
        self.targets = torch.tensor([int(sample[1]) for sample in samples], dtype=torch.long)

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, idx: int):
        return self.inputs[idx], int(self.targets[idx])


def _class_histogram(labels: Sequence[int]) -> Dict[str, int]:
    return {str(k): int(v) for k, v in Counter(labels).items()}


def _default_cifar_transforms(image_size: int, augment: bool, normalize: bool):
    train_steps = []
    if augment:
        train_steps.extend(
            [
                transforms.RandomCrop(image_size, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )
    train_steps.append(transforms.ToTensor())
    test_steps = [transforms.ToTensor()]
    if normalize:
        normalization = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        train_steps.append(normalization)
        test_steps.append(normalization)
    train_transform = transforms.Compose(train_steps)
    test_transform = transforms.Compose(test_steps)
    return train_transform, test_transform


def _label_histogram_similarity(clients: List[ClientData], num_classes: int) -> torch.Tensor:
    histograms = torch.zeros((len(clients), num_classes), dtype=torch.float32)
    for row, client in enumerate(clients):
        for class_id, count in client.metadata.get("class_hist", {}).items():
            histograms[row, int(class_id)] = float(count)
    normalized = torch.nn.functional.normalize(histograms, dim=1)
    return normalized @ normalized.t()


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


def _digits_transform(image_size: int, normalize: bool):
    steps = [
        transforms.Lambda(lambda x: x if isinstance(x, Image.Image) else Image.fromarray(np.array(x))),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),
    ]
    if normalize:
        steps.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    return transforms.Compose(steps)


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
        train_transform, test_transform = _default_cifar_transforms(
            config.image_size,
            augment=config.augment,
            normalize=config.normalize,
        )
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
            if config.coupled_test_partition:
                train_partition, test_partition = build_coupled_dirichlet_partitions(
                    train_labels,
                    test_labels,
                    num_clients=config.num_clients,
                    alpha=config.dirichlet_alpha,
                    seed=seed,
                )
            else:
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
        exact_similarity = None
        if config.similarity_source == "label_histogram":
            exact_similarity = _label_histogram_similarity(clients, 10 if name == "cifar10" else 100)
        elif config.similarity_source != "input_prototype":
            raise ValueError(f"Unsupported CIFAR similarity source: {config.similarity_source}")
        return DatasetBundle(
            clients=clients,
            global_train_dataset=train_dataset,
            global_test_dataset=test_dataset,
            num_classes=10 if name == "cifar10" else 100,
            in_channels=3,
            input_shape=(3, config.image_size, config.image_size),
            loss_name="ce",
            exact_similarity=exact_similarity,
        )

    if name == "digits5":
        return _build_digits5_bundle(config, seed)

    raise ValueError(f"Unsupported dataset: {config.name}")


def _build_digits5_bundle(config: DatasetConfig, seed: int) -> DatasetBundle:
    if config.num_clients != len(config.digits5_domains) * config.clients_per_domain:
        raise ValueError("num_clients must equal len(digits5_domains) * clients_per_domain.")
    if not 0.0 < config.digits5_train_fraction <= 1.0:
        raise ValueError("digits5_train_fraction must be in (0, 1].")
    if (
        config.digits5_train_samples_per_domain is not None
        and config.digits5_train_samples_per_domain < 1
    ):
        raise ValueError("digits5_train_samples_per_domain must be positive when set.")
    if config.digits5_train_subset not in {"head", "random"}:
        raise ValueError("digits5_train_subset must be either 'head' or 'random'.")

    root = resolve_project_path(config.path)
    transform = _digits_transform(config.image_size, normalize=config.normalize)
    loaded_domains = [
        (domain, *_load_digits_domain(domain, root, transform))
        for domain in config.digits5_domains
    ]

    train_parts = []
    for domain_idx, (_, train_dataset, _) in enumerate(loaded_domains):
        sample_count = max(1, int(len(train_dataset) * config.digits5_train_fraction))
        if config.digits5_train_samples_per_domain is not None:
            sample_count = min(sample_count, config.digits5_train_samples_per_domain)
        train_parts.append(
            _subset_digits_train_data(
                train_dataset,
                sample_count,
                strategy=config.digits5_train_subset,
                seed=seed + 1009 * domain_idx,
            )
        )
    if config.digits5_balance_train:
        balanced_train_size = min(len(dataset) for dataset in train_parts)
        train_parts = [_head_subset(dataset, balanced_train_size) for dataset in train_parts]

    test_parts = [test_dataset for _, _, test_dataset in loaded_domains]
    if config.digits5_balance_test:
        balanced_test_size = min(len(dataset) for dataset in test_parts)
        if config.digits5_max_test_samples_per_domain is not None:
            balanced_test_size = min(balanced_test_size, config.digits5_max_test_samples_per_domain)
        test_parts = [_head_subset(dataset, balanced_test_size) for dataset in test_parts]
    elif config.digits5_max_test_samples_per_domain is not None:
        test_parts = [
            _head_subset(dataset, min(len(dataset), config.digits5_max_test_samples_per_domain))
            for dataset in test_parts
        ]

    if config.cache_transforms:
        train_parts = [MaterializedDataset(dataset) for dataset in train_parts]
        test_parts = [MaterializedDataset(dataset) for dataset in test_parts]

    clients: List[ClientData] = []
    global_train_parts: List[Dataset] = []
    global_test_parts: List[Dataset] = []
    next_client_id = 0
    for (domain, _, _), train_dataset, test_dataset in zip(loaded_domains, train_parts, test_parts):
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


def _head_subset(dataset: Dataset, size: int) -> Dataset:
    if size >= len(dataset):
        return dataset
    return Subset(dataset, range(size))


def _subset_digits_train_data(dataset: Dataset, size: int, strategy: str, seed: int) -> Dataset:
    if size >= len(dataset):
        return dataset
    if strategy == "head":
        return _head_subset(dataset, size)
    indices = np.random.default_rng(seed).permutation(len(dataset))[:size].tolist()
    return Subset(dataset, indices)


_DIGITS5_DIRECTORY_ALIASES = {
    "mnist": ("MNIST", "mnist"),
    "svhn": ("SVHN", "svhn"),
    "usps": ("USPS", "usps"),
    "synthdigits": ("SynthDigits", "synthdigits", "synth_digits"),
    "mnist_m": ("MNIST_M", "MNIST-M", "mnist_m", "mnist-m"),
}


def _digits5_search_roots(root: Path) -> List[Path]:
    candidates = [
        root,
        root / "digits5",
        root / "digits",
        root / "data",
        root / "data" / "digits",
    ]
    unique = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _preprocessed_domain_directory(domain: str, root: Path) -> Path | None:
    aliases = _DIGITS5_DIRECTORY_ALIASES.get(domain, (domain,))
    for search_root in _digits5_search_roots(root):
        for alias in aliases:
            candidate = search_root / alias
            if (candidate / "test.pkl").exists() and (
                (candidate / "train.pkl").exists() or (candidate / "partitions").exists()
            ):
                return candidate
    return None


def _partition_sort_key(path: Path) -> int:
    suffix = path.stem.removeprefix("train_part")
    return int(suffix) if suffix.isdigit() else 0


def _load_preprocessed_digits_domain(domain_root: Path, transform):
    partitions = sorted(
        (domain_root / "partitions").glob("train_part*.pkl"),
        key=_partition_sort_key,
    )
    train_files = partitions or [domain_root / "train.pkl"]
    train = PickledDigitsDataset(train_files, transform=transform)
    test = PickledDigitsDataset([domain_root / "test.pkl"], transform=transform)
    return train, test


def _load_digits_domain(domain: str, root: Path, transform):
    domain = domain.lower()
    preprocessed_root = _preprocessed_domain_directory(domain, root)
    if preprocessed_root is not None:
        return _load_preprocessed_digits_domain(preprocessed_root, transform)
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
    for search_root in _digits5_search_roots(root):
        image_folder_root = search_root / domain
        train_folder = image_folder_root / "train"
        test_folder = image_folder_root / "test"
        if train_folder.exists() and test_folder.exists():
            train = datasets.ImageFolder(train_folder, transform=transform)
            test = datasets.ImageFolder(test_folder, transform=transform)
            return train, test
    raise FileNotFoundError(
        f"Digits-5 domain '{domain}' not found below {root}. Expected the FedBN pickle layout, "
        "a torchvision-supported domain, or train/test ImageFolder directories."
    )
