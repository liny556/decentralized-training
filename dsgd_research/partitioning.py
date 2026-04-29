from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np


def build_pathological_partition(
    labels: Sequence[int],
    num_clients: int,
    classes_per_client: int,
    seed: int,
) -> Dict[int, List[int]]:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    classes = np.unique(labels).tolist()
    by_class = {cls: rng.permutation(np.where(labels == cls)[0]).tolist() for cls in classes}

    client_classes = []
    cursor = 0
    for client_id in range(num_clients):
        selected = [classes[(cursor + offset) % len(classes)] for offset in range(classes_per_client)]
        client_classes.append(selected)
        cursor = (cursor + classes_per_client) % len(classes)

    partition = defaultdict(list)
    ownership = defaultdict(list)
    for client_id, selected in enumerate(client_classes):
        for cls in selected:
            ownership[cls].append(client_id)

    for cls, indices in by_class.items():
        owners = ownership[cls]
        shards = np.array_split(indices, len(owners))
        for owner, shard in zip(owners, shards):
            partition[owner].extend(shard.tolist())
    return {client_id: sorted(indices) for client_id, indices in partition.items()}


def build_dirichlet_partition(
    labels: Sequence[int],
    num_clients: int,
    alpha: float,
    seed: int,
) -> Dict[int, List[int]]:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    partition = defaultdict(list)
    for cls in classes:
        cls_indices = rng.permutation(np.where(labels == cls)[0])
        proportions = rng.dirichlet(alpha=np.full(num_clients, alpha))
        cut_points = (np.cumsum(proportions) * len(cls_indices)).astype(int)[:-1]
        splits = np.split(cls_indices, cut_points)
        for client_id, shard in enumerate(splits):
            partition[client_id].extend(shard.tolist())
    return {client_id: sorted(indices) for client_id, indices in partition.items()}


def even_partition(indices: Sequence[int], num_clients: int) -> Dict[int, List[int]]:
    chunks = np.array_split(np.asarray(indices), num_clients)
    return {client_id: chunk.tolist() for client_id, chunk in enumerate(chunks)}
