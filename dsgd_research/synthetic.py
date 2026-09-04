from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset

SUPPORTED_SIGNAL_LAYOUTS = (
    "clustered",
    "paper_noniid",
    "non_iid_imbalanced",
    "alternating",
    "non_iid_balanced_alternating",
    "random",
)
SIGNAL_LAYOUT_ALIASES = {
    "paper_non_iid": "paper_noniid",
    "non_iid_imbalanced": "paper_noniid",
    "non_iid_clustered_imbalanced": "paper_noniid",
    "balanced_alternating": "alternating",
    "non_iid_balanced_alternating": "alternating",
}


@dataclass
class SyntheticClientSpec:
    client_id: int
    signal_class: int
    mu: torch.Tensor
    train_dataset: TensorDataset
    test_dataset: TensorDataset
    metadata: Dict


def _build_mu_bank(dimension: int, signal_classes: int, signal_norm: float) -> torch.Tensor:
    if signal_classes > dimension:
        raise ValueError("signal_classes must be no larger than dimension.")
    mu_bank = torch.zeros(signal_classes, dimension, dtype=torch.float32)
    for idx in range(signal_classes):
        mu_bank[idx, idx] = signal_norm
    return mu_bank


def _normalize_signal_layout(layout: str) -> str:
    normalized = layout.strip().lower().replace("-", "_")
    return SIGNAL_LAYOUT_ALIASES.get(normalized, normalized)


def assign_signal_classes(num_clients: int, signal_classes: int, layout: str) -> List[int]:
    layout = _normalize_signal_layout(layout)
    base = [idx % signal_classes for idx in range(num_clients)]
    if layout == "clustered":
        block = int(np.ceil(num_clients / signal_classes))
        labels = []
        for cls in range(signal_classes):
            labels.extend([cls] * block)
        return labels[:num_clients]
    if layout == "paper_noniid":
        if num_clients != 20 or signal_classes != 4:
            raise ValueError("paper_noniid layout expects num_clients=20 and signal_classes=4.")
        return [0] + [1] * 3 + [2] * 6 + [3] * 10
    if layout == "alternating":
        return base
    if layout == "random":
        rng = np.random.default_rng()
        labels = rng.integers(0, signal_classes, size=num_clients).tolist()
        return labels
    supported = ", ".join(SUPPORTED_SIGNAL_LAYOUTS)
    raise ValueError(f"Unsupported signal layout: {layout}. Supported layouts: {supported}.")


def _project_noise(noise: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    if basis.numel() == 0:
        return noise
    coeffs = noise @ basis.t()
    return noise - coeffs @ basis


def _make_split(
    num_samples: int,
    mu: torch.Tensor,
    signal_bank: torch.Tensor,
    noise_std: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = torch.randint(0, 2, (num_samples,), dtype=torch.long) * 2 - 1
    y_float = labels.float().unsqueeze(1)
    patch_signal = y_float * mu.unsqueeze(0)
    raw_noise = torch.randn(num_samples, mu.shape[0]) * noise_std
    basis = torch.nn.functional.normalize(signal_bank, dim=1)
    patch_noise = _project_noise(raw_noise, basis)
    x = torch.stack([patch_signal, patch_noise], dim=1)
    targets = (labels > 0).float()
    return x, targets, labels


def build_synthetic_clients(
    num_clients: int,
    train_size: int,
    test_size: int,
    dimension: int,
    signal_classes: int,
    signal_norm: float,
    noise_std: float,
    signal_layout: str,
) -> Tuple[List[SyntheticClientSpec], torch.Tensor]:
    mu_bank = _build_mu_bank(dimension, signal_classes, signal_norm)
    assignments = assign_signal_classes(num_clients, signal_classes, signal_layout)
    clients: List[SyntheticClientSpec] = []
    for client_id, cls in enumerate(assignments):
        mu = mu_bank[cls]
        train_x, train_targets, train_labels = _make_split(train_size, mu, mu_bank, noise_std)
        test_x, test_targets, test_labels = _make_split(test_size, mu, mu_bank, noise_std)
        metadata = {
            "domain": f"signal_{cls}",
            "class_hist": {"neg": int((train_labels < 0).sum()), "pos": int((train_labels > 0).sum())},
            "train_size": train_size,
            "test_size": test_size,
            "signal_class": cls,
        }
        clients.append(
            SyntheticClientSpec(
                client_id=client_id,
                signal_class=cls,
                mu=mu,
                train_dataset=TensorDataset(train_x, train_targets),
                test_dataset=TensorDataset(test_x, test_targets),
                metadata=metadata,
            )
        )
    return clients, mu_bank


def exact_similarity_matrix(assignments: Sequence[int], mu_bank: torch.Tensor) -> torch.Tensor:
    num_clients = len(assignments)
    result = torch.zeros((num_clients, num_clients), dtype=torch.float32)
    for i in range(num_clients):
        mu_i = mu_bank[assignments[i]]
        denom = mu_i.dot(mu_i).clamp_min(1e-12)
        for j in range(num_clients):
            mu_j = mu_bank[assignments[j]]
            result[i, j] = mu_i.dot(mu_j) / denom
    return result
