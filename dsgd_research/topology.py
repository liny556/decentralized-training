from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch


@dataclass
class TopologyInfo:
    name: str
    matrix: torch.Tensor
    lambda2: float
    spectral_gap: float
    degrees: np.ndarray


def _compute_lambda2(matrix: torch.Tensor) -> float:
    eigvals = torch.linalg.eigvals(matrix).cpu().numpy()
    magnitudes = np.sort(np.abs(eigvals))[::-1]
    return float(magnitudes[1]) if len(magnitudes) > 1 else 0.0


def generate_topology_matrix(name: str, size: int) -> torch.Tensor:
    result = torch.zeros((size, size), dtype=torch.float32)
    if name == "all":
        result = torch.ones((size, size), dtype=torch.float32) / size
    elif name == "single":
        result.fill_diagonal_(1.0)
    elif name == "ring":
        for i in range(size):
            result[i, i] = 1.0 / 3.0
            result[i, (i - 1 + size) % size] = 1.0 / 3.0
            result[i, (i + 1) % size] = 1.0 / 3.0
    elif name == "star":
        for i in range(size):
            result[i, i] = 1.0 - 1.0 / size
            result[0, i] = 1.0 / size
            result[i, 0] = 1.0 / size
    elif name == "meshgrid":
        rows = int(np.sqrt(size))
        while size % rows != 0:
            rows -= 1
        cols = size // rows
        adjacency = np.zeros((size, size), dtype=np.float32)
        for idx in range(size):
            adjacency[idx, idx] = 1.0
            if (idx + 1) % cols != 0:
                adjacency[idx, idx + 1] = 1.0
                adjacency[idx + 1, idx] = 1.0
            if idx + cols < size:
                adjacency[idx, idx + cols] = 1.0
                adjacency[idx + cols, idx] = 1.0
        neighborhoods = [np.nonzero(adjacency[i])[0] for i in range(size)]
        for i in range(size):
            for j in neighborhoods[i]:
                if i != j:
                    adjacency[i, j] = 1.0 / max(len(neighborhoods[i]), len(neighborhoods[j]))
            adjacency[i, i] = 2.0 - adjacency[i].sum()
        result = torch.tensor(adjacency, dtype=torch.float32)
    elif name == "exponential":
        offsets = []
        step = 1
        while step < size:
            offsets.append(step)
            step *= 2
        for i in range(size):
            neighbors = {i}
            for offset in offsets:
                neighbors.add((i + offset) % size)
                neighbors.add((i - offset) % size)
            weight = 1.0 / len(neighbors)
            for j in neighbors:
                result[i, j] = weight
    else:
        raise ValueError(f"Unsupported topology: {name}")
    validate_matrix(result)
    return result


def similarity_aware_topology(
    prototypes: torch.Tensor,
    reference_topology: str,
    top_k: Optional[int] = None,
) -> torch.Tensor:
    prototypes = torch.nn.functional.normalize(prototypes.float(), dim=1)
    similarity = prototypes @ prototypes.t()
    similarity = torch.clamp(similarity, min=0.0)
    similarity.fill_diagonal_(0.0)
    n_clients = similarity.shape[0]

    if top_k is None:
        reference = generate_topology_matrix(reference_topology, n_clients)
        top_k = int((reference > 0).sum(dim=1).float().mean().item()) - 1
        top_k = max(top_k, 1)

    adjacency = torch.zeros_like(similarity)
    for i in range(n_clients):
        if top_k >= n_clients - 1:
            neighbors = torch.arange(n_clients)
        else:
            neighbors = torch.topk(similarity[i], k=top_k).indices
        adjacency[i, neighbors] = similarity[i, neighbors]
    adjacency = torch.maximum(adjacency, adjacency.t())
    adjacency.fill_diagonal_(0.0)

    strengths = adjacency.sum(dim=1)
    scale = torch.max(strengths).item()
    if scale <= 0:
        return generate_topology_matrix("single", n_clients)

    matrix = adjacency / scale
    matrix.fill_diagonal_(0.0)
    diag = 1.0 - matrix.sum(dim=1)
    matrix += torch.diag(diag)
    validate_matrix(matrix)
    return matrix


def build_topology(
    name: str,
    size: int,
    prototypes: Optional[torch.Tensor] = None,
    similarity_reference: str = "ring",
    similarity_knn: Optional[int] = None,
) -> TopologyInfo:
    if name == "similarity_aware":
        if prototypes is None:
            raise ValueError("similarity_aware topology requires client prototypes.")
        matrix = similarity_aware_topology(prototypes, similarity_reference, similarity_knn)
    else:
        matrix = generate_topology_matrix(name, size)
    lambda2 = _compute_lambda2(matrix)
    degree = (matrix > 0).sum(dim=1).cpu().numpy() - 1
    return TopologyInfo(
        name=name,
        matrix=matrix,
        lambda2=lambda2,
        spectral_gap=1.0 - lambda2,
        degrees=degree,
    )


def validate_matrix(matrix: torch.Tensor, atol: float = 1e-6) -> None:
    if not torch.allclose(matrix, matrix.t(), atol=atol):
        raise ValueError("Topology matrix must be symmetric.")
    ones = torch.ones(matrix.shape[0], dtype=matrix.dtype)
    if not torch.allclose(matrix.sum(dim=0), ones, atol=atol):
        raise ValueError("Topology matrix must be column stochastic.")
    if not torch.allclose(matrix.sum(dim=1), ones, atol=atol):
        raise ValueError("Topology matrix must be row stochastic.")


def save_topology(path: Path, info: TopologyInfo) -> None:
    np.savetxt(path, info.matrix.cpu().numpy(), delimiter=",")


def topology_similarity_score(matrix: torch.Tensor, similarity: torch.Tensor, horizon: int) -> torch.Tensor:
    power = torch.eye(matrix.shape[0], dtype=matrix.dtype)
    scores = torch.zeros(matrix.shape[0], dtype=matrix.dtype)
    for _ in range(horizon):
        weighted = power * similarity
        scores += weighted.sum(dim=1)
        power = power @ matrix
    return scores


def topology_signal_statistics(
    matrix: torch.Tensor,
    same_type: torch.Tensor,
    horizon: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute S_k(T), Q_k(T), and G_k(T) from the cumulative graph filter."""
    if horizon < 1:
        raise ValueError("horizon must be positive.")
    if same_type.shape != matrix.shape:
        raise ValueError("same_type must have the same shape as the mixing matrix.")

    power = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    cumulative = torch.zeros_like(matrix)
    for _ in range(horizon):
        cumulative.add_(power)
        power = power @ matrix
    signal_exposure = (cumulative * same_type.to(cumulative)).sum(dim=1)
    diffusion_energy = cumulative.square().sum(dim=1)
    topology_factor = signal_exposure.square() / diffusion_energy.clamp_min(1e-12)
    return signal_exposure, diffusion_energy, topology_factor
