from __future__ import annotations

import unittest
from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import ConcatDataset, TensorDataset

from dsgd_research.config import DatasetConfig, ExperimentConfig, ModelConfig, TrainingConfig
from dsgd_research.datasets import ClientData, DatasetBundle
from dsgd_research.models import build_model
from dsgd_research.partitioning import (
    build_coupled_dirichlet_partitions,
    build_pathological_partition,
)
from dsgd_research.placement import apply_client_placement
from dsgd_research.runner import _build_trainers


class HuangCifarTests(unittest.TestCase):
    def test_huang_cnn_output_shape(self) -> None:
        model = build_model("huang_cnn", num_classes=10)
        output = model(torch.randn(4, 3, 32, 32))
        self.assertEqual(tuple(output.shape), (4, 10))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 121_182)

    def test_huang_cnn_cifar100_output_shape(self) -> None:
        model = build_model("huang_cnn", num_classes=100)
        output = model(torch.randn(4, 3, 32, 32))
        self.assertEqual(tuple(output.shape), (4, 100))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 128_832)

    def test_pathological_partition_has_eight_classes_per_client(self) -> None:
        labels = np.repeat(np.arange(10), 5000)
        partition = build_pathological_partition(labels, num_clients=10, classes_per_client=8, seed=1)
        class_counts = [len(np.unique(labels[partition[client_id]])) for client_id in range(10)]
        self.assertEqual(class_counts, [8] * 10)

    def test_cifar100_pathological_partition_has_twenty_classes_per_client(self) -> None:
        labels = np.repeat(np.arange(100), 500)
        partition = build_pathological_partition(labels, num_clients=10, classes_per_client=20, seed=1)
        class_counts = [len(np.unique(labels[partition[client_id]])) for client_id in range(10)]
        self.assertEqual(class_counts, [20] * 10)
        self.assertEqual(sum(map(len, partition.values())), 50_000)

    def test_coupled_dirichlet_preserves_totals_and_matches_private_distributions(self) -> None:
        train_labels = np.repeat(np.arange(10), 5000)
        test_labels = np.repeat(np.arange(10), 1000)
        train_partition, test_partition = build_coupled_dirichlet_partitions(
            train_labels,
            test_labels,
            num_clients=10,
            alpha=0.8,
            seed=1,
        )
        self.assertEqual(sum(map(len, train_partition.values())), 50_000)
        self.assertEqual(sum(map(len, test_partition.values())), 10_000)

        similarities = []
        for client_id in range(10):
            train_hist = np.bincount(train_labels[train_partition[client_id]], minlength=10)
            test_hist = np.bincount(test_labels[test_partition[client_id]], minlength=10)
            cosine = float(train_hist @ test_hist) / (
                float(np.linalg.norm(train_hist) * np.linalg.norm(test_hist))
            )
            similarities.append(cosine)
        self.assertGreater(float(np.mean(similarities)), 0.98)

    def test_client_shuffle_is_independent_of_topology_position(self) -> None:
        random_bundle = self._tiny_bundle()
        similar_bundle = self._tiny_bundle()
        apply_client_placement(random_bundle, "random", seed=7)
        apply_client_placement(similar_bundle, "label_similarity_greedy", seed=7)

        config = ExperimentConfig(
            experiment_name="loader_order_test",
            seed=7,
            device="cpu",
            method="dsgd",
            dataset=DatasetConfig(name="cifar10", num_clients=6),
            model=ModelConfig(name="huang_cnn", num_classes=10),
            training=TrainingConfig(
                rounds=1,
                batch_size=5,
                scheduler="none",
                num_workers=0,
            ),
        )
        base_model = build_model("huang_cnn", num_classes=10)
        base_state = deepcopy(base_model.state_dict())
        random_trainers = _build_trainers(config, random_bundle, torch.device("cpu"), base_state)
        similar_trainers = _build_trainers(config, similar_bundle, torch.device("cpu"), base_state)

        random_batches = {
            trainer.client_id: next(iter(trainer.train_loader))[1].tolist()
            for trainer in random_trainers
        }
        similar_batches = {
            trainer.client_id: next(iter(trainer.train_loader))[1].tolist()
            for trainer in similar_trainers
        }
        self.assertEqual(random_batches, similar_batches)

    @staticmethod
    def _tiny_bundle() -> DatasetBundle:
        clients = []
        for client_id in range(6):
            inputs = torch.full((10, 3, 32, 32), float(client_id))
            targets = torch.arange(10)
            dataset = TensorDataset(inputs, targets)
            histogram = torch.zeros(3)
            histogram[client_id // 2] = 1.0
            clients.append(
                ClientData(
                    client_id=client_id,
                    train_dataset=dataset,
                    test_dataset=dataset,
                    metadata={"class_hist": {str(client_id // 2): 10}},
                    prototype=histogram,
                    train_indices=list(range(10)),
                    test_indices=list(range(10)),
                )
            )
        prototypes = torch.stack([client.prototype for client in clients])
        similarity = prototypes @ prototypes.t()
        return DatasetBundle(
            clients=clients,
            global_train_dataset=ConcatDataset([client.train_dataset for client in clients]),
            global_test_dataset=ConcatDataset([client.test_dataset for client in clients]),
            num_classes=10,
            in_channels=3,
            input_shape=(3, 32, 32),
            loss_name="ce",
            exact_similarity=similarity,
        )


if __name__ == "__main__":
    unittest.main()
