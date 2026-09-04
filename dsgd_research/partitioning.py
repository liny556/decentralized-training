from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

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


def build_coupled_dirichlet_partitions(
    train_labels: Sequence[int],
    test_labels: Sequence[int],
    num_clients: int,
    alpha: float,
    seed: int,
    min_train_size: int = 10,
    min_test_size: int = 1,
    max_attempts: int = 1000,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """Partition train/test with one shared class-wise Dirichlet draw.

    Sharing each class's proportions makes every client's private test
    distribution match its local training distribution in expectation.
    """
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be positive.")
    rng = np.random.default_rng(seed)
    train_labels = np.asarray(train_labels)
    test_labels = np.asarray(test_labels)
    classes = np.union1d(np.unique(train_labels), np.unique(test_labels))

    for _ in range(max_attempts):
        train_partition = defaultdict(list)
        test_partition = defaultdict(list)
        for cls in classes:
            proportions = rng.dirichlet(np.full(num_clients, alpha))
            train_indices = rng.permutation(np.where(train_labels == cls)[0])
            test_indices = rng.permutation(np.where(test_labels == cls)[0])
            train_counts = rng.multinomial(len(train_indices), proportions)
            test_counts = rng.multinomial(len(test_indices), proportions)

            train_cursor = 0
            test_cursor = 0
            for client_id, (train_count, test_count) in enumerate(zip(train_counts, test_counts)):
                train_end = train_cursor + int(train_count)
                test_end = test_cursor + int(test_count)
                train_partition[client_id].extend(train_indices[train_cursor:train_end].tolist())
                test_partition[client_id].extend(test_indices[test_cursor:test_end].tolist())
                train_cursor = train_end
                test_cursor = test_end

        train_sizes = [len(train_partition[client_id]) for client_id in range(num_clients)]
        test_sizes = [len(test_partition[client_id]) for client_id in range(num_clients)]
        if min(train_sizes) >= min_train_size and min(test_sizes) >= min_test_size:
            return (
                {client_id: sorted(train_partition[client_id]) for client_id in range(num_clients)},
                {client_id: sorted(test_partition[client_id]) for client_id in range(num_clients)},
            )

    raise RuntimeError(
        "Could not sample a non-empty coupled Dirichlet partition after "
        f"{max_attempts} attempts (alpha={alpha}, clients={num_clients})."
    )


def even_partition(indices: Sequence[int], num_clients: int) -> Dict[int, List[int]]:
    chunks = np.array_split(np.asarray(indices), num_clients)
    return {client_id: chunk.tolist() for client_id, chunk in enumerate(chunks)}
