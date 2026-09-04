from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from .datasets import DatasetBundle


def _ring_score(order: List[int], similarity: torch.Tensor) -> float:
    if len(order) <= 1:
        return 1.0
    return float(
        np.mean(
            [
                float(similarity[order[position], order[(position + 1) % len(order)]].item())
                for position in range(len(order))
            ]
        )
    )


def _greedy_similarity_ring(similarity: torch.Tensor) -> List[int]:
    """Build and locally improve a high-similarity Hamiltonian cycle."""
    size = similarity.shape[0]
    if size <= 2:
        return list(range(size))

    best_order: List[int] | None = None
    best_score = float("-inf")
    for start in range(size):
        order = [start]
        remaining = set(range(size)) - {start}
        while remaining:
            current = order[-1]
            next_client = max(remaining, key=lambda idx: (float(similarity[current, idx]), -idx))
            order.append(next_client)
            remaining.remove(next_client)
        score = _ring_score(order, similarity)
        if score > best_score:
            best_order = order
            best_score = score

    if best_order is None:
        raise RuntimeError("Failed to construct client placement.")

    improved = True
    while improved:
        improved = False
        for left in range(1, size - 1):
            for right in range(left + 1, size):
                candidate = best_order[:left] + list(reversed(best_order[left : right + 1])) + best_order[right + 1 :]
                score = _ring_score(candidate, similarity)
                if score > best_score + 1e-12:
                    best_order = candidate
                    best_score = score
                    improved = True
    return best_order


def _domain_groups(bundle: DatasetBundle) -> List[List[int]]:
    groups: Dict[str, List[int]] = {}
    for index, client in enumerate(bundle.clients):
        domain = str(client.metadata.get("domain", "default"))
        groups.setdefault(domain, []).append(index)
    return list(groups.values())


def _domain_alternating_order(bundle: DatasetBundle) -> List[int]:
    groups = _domain_groups(bundle)
    max_group_size = max((len(group) for group in groups), default=0)
    return [
        group[offset]
        for offset in range(max_group_size)
        for group in groups
        if offset < len(group)
    ]


def _signal_type(client) -> str | None:
    value = client.metadata.get("signal_class", client.metadata.get("domain"))
    return None if value is None else str(value)


def _same_type_ring_fraction(order: List[int], bundle: DatasetBundle) -> float:
    if len(order) <= 1:
        return 1.0
    original_clients = bundle.clients
    matches = []
    for position, original_index in enumerate(order):
        next_index = order[(position + 1) % len(order)]
        left = _signal_type(original_clients[original_index])
        right = _signal_type(original_clients[next_index])
        if left is not None and right is not None:
            matches.append(float(left == right))
    return float(np.mean(matches)) if matches else float("nan")


def apply_client_placement(bundle: DatasetBundle, strategy: str, seed: int) -> Dict:
    """Reorder clients while preserving their IDs, data, and a fixed topology."""
    strategy = strategy.lower()
    size = len(bundle.clients)
    if bundle.exact_similarity is None:
        prototypes = torch.stack([client.prototype.float() for client in bundle.clients])
        normalized = torch.nn.functional.normalize(prototypes, dim=1)
        similarity = normalized @ normalized.t()
    else:
        similarity = bundle.exact_similarity.float().clone()

    if strategy == "identity":
        order = list(range(size))
    elif strategy == "random":
        order = np.random.default_rng(seed + 104729).permutation(size).tolist()
    elif strategy in {"domain_grouped", "domain_clustered"}:
        order = [index for group in _domain_groups(bundle) for index in group]
    elif strategy == "domain_alternating":
        order = _domain_alternating_order(bundle)
    elif strategy in {"label_similarity_greedy", "feature_similarity_greedy"}:
        order = _greedy_similarity_ring(similarity)
    else:
        raise ValueError(f"Unsupported client placement strategy: {strategy}")

    original_clients = list(bundle.clients)
    same_type_ring_fraction = _same_type_ring_fraction(order, bundle)
    bundle.clients = [original_clients[index] for index in order]
    index_tensor = torch.tensor(order, dtype=torch.long)
    if bundle.exact_similarity is not None:
        bundle.exact_similarity = bundle.exact_similarity[index_tensor][:, index_tensor]

    positions = []
    for position, original_index in enumerate(order):
        client = bundle.clients[position]
        client.metadata["topology_position"] = position
        previous_index = order[(position - 1) % size]
        next_index = order[(position + 1) % size]
        positions.append(
            {
                "topology_position": position,
                "client_id": client.client_id,
                "domain": client.metadata.get("domain"),
                "class_hist": client.metadata.get("class_hist"),
                "previous_client_id": original_clients[previous_index].client_id,
                "next_client_id": original_clients[next_index].client_id,
                "previous_similarity": float(similarity[original_index, previous_index].item()),
                "next_similarity": float(similarity[original_index, next_index].item()),
            }
        )

    return {
        "strategy": strategy,
        "client_ids_by_topology_position": [client.client_id for client in bundle.clients],
        "mean_ring_edge_similarity": _ring_score(order, similarity),
        "same_type_ring_fraction": same_type_ring_fraction,
        "positions": positions,
    }
