from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dsgd_research.config import DatasetConfig
from dsgd_research.datasets import MaterializedDataset, build_dataset_bundle
from dsgd_research.models import build_model
from dsgd_research.placement import apply_client_placement


class HuangDigits5Tests(unittest.TestCase):
    def test_materialized_dataset_preserves_samples(self) -> None:
        inputs = torch.randn(4, 3, 8, 8)
        targets = torch.tensor([1, 3, 5, 7])
        source = torch.utils.data.TensorDataset(inputs, targets)
        cached = MaterializedDataset(source)

        self.assertEqual(len(cached), len(source))
        for index in range(len(source)):
            self.assertTrue(torch.equal(cached[index][0], source[index][0]))
            self.assertEqual(cached[index][1], int(source[index][1]))

    def test_huang_digits_cnn_matches_referenced_architecture(self) -> None:
        model = build_model("huang_digits_cnn", num_classes=10)
        output = model(torch.randn(2, 3, 28, 28))
        self.assertEqual(tuple(output.shape), (2, 10))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 14_219_210)

    def test_huang_digits_cnn_no_bn_only_removes_batch_norm(self) -> None:
        baseline = build_model("huang_digits_cnn", num_classes=10)
        no_bn = build_model("huang_digits_cnn_no_bn", num_classes=10)

        output = no_bn(torch.randn(2, 3, 28, 28))
        self.assertEqual(tuple(output.shape), (2, 10))
        self.assertFalse(
            any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in no_bn.modules())
        )
        baseline_non_bn = {
            name: value.shape
            for name, value in baseline.state_dict().items()
            if not name.startswith(("bn1.", "bn2.", "bn3.", "bn4.", "bn5."))
        }
        no_bn_shapes = {name: value.shape for name, value in no_bn.state_dict().items()}
        self.assertEqual(baseline_non_bn, no_bn_shapes)

    def test_huang_digits_cnn_no_bn_kaiming_is_finite(self) -> None:
        model = build_model("huang_digits_cnn_no_bn_kaiming", num_classes=10)
        output = model(torch.randn(2, 3, 28, 28))

        self.assertEqual(tuple(output.shape), (2, 10))
        self.assertTrue(torch.isfinite(output).all())
        self.assertFalse(
            any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in model.modules())
        )

    def test_preprocessed_five_domain_bundle_is_balanced(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "data" / "digits"
            domain_specs = {
                "MNIST": (28, 28),
                "SVHN": (32, 32, 3),
                "USPS": (16, 16),
                "SynthDigits": (32, 32, 3),
                "MNIST_M": (28, 28, 3),
            }
            for offset, (domain, shape) in enumerate(domain_specs.items()):
                directory = root / domain
                (directory / "partitions").mkdir(parents=True)
                train_images = np.full((20, *shape), offset * 20, dtype=np.uint8)
                train_labels = np.arange(20, dtype=np.int64) % 10
                test_images = np.full((12 + offset, *shape), offset * 20, dtype=np.uint8)
                test_labels = np.arange(12 + offset, dtype=np.int64) % 10
                with (directory / "partitions" / "train_part0.pkl").open("wb") as handle:
                    pickle.dump((train_images, train_labels), handle)
                with (directory / "test.pkl").open("wb") as handle:
                    pickle.dump((test_images, test_labels), handle)

            config = DatasetConfig(
                name="digits5",
                path=str(Path(temporary_directory)),
                num_clients=5,
                clients_per_domain=1,
                image_size=28,
                digits5_domains=["mnist", "svhn", "usps", "synthdigits", "mnist_m"],
                digits5_train_fraction=0.5,
                digits5_balance_train=True,
                digits5_balance_test=True,
                prototype_samples=4,
            )
            bundle = build_dataset_bundle(config, seed=3)

            self.assertEqual([len(client.train_dataset) for client in bundle.clients], [10] * 5)
            self.assertEqual([len(client.test_dataset) for client in bundle.clients], [12] * 5)
            self.assertEqual(len(bundle.global_train_dataset), 50)
            self.assertEqual(len(bundle.global_test_dataset), 60)
            self.assertEqual(tuple(bundle.clients[0].train_dataset[0][0].shape), (3, 28, 28))

            placement = apply_client_placement(bundle, "feature_similarity_greedy", seed=3)
            self.assertEqual(placement["strategy"], "feature_similarity_greedy")
            self.assertEqual(
                {position["domain"] for position in placement["positions"]},
                {"mnist", "svhn", "usps", "synthdigits", "mnist_m"},
            )

    def test_topology_sensitive_subset_and_domain_placements(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "digits"
            domains = ["MNIST", "SVHN", "USPS", "SynthDigits", "MNIST_M"]
            for offset, domain in enumerate(domains):
                directory = root / domain
                directory.mkdir(parents=True)
                shape = (28, 28, 3)
                train_images = np.full((40, *shape), offset * 20, dtype=np.uint8)
                train_labels = np.arange(40, dtype=np.int64) % 10
                test_images = np.full((20, *shape), offset * 20, dtype=np.uint8)
                test_labels = np.arange(20, dtype=np.int64) % 10
                with (directory / "train.pkl").open("wb") as handle:
                    pickle.dump((train_images, train_labels), handle)
                with (directory / "test.pkl").open("wb") as handle:
                    pickle.dump((test_images, test_labels), handle)

            config = DatasetConfig(
                name="digits5",
                path=str(Path(temporary_directory)),
                num_clients=20,
                clients_per_domain=4,
                image_size=28,
                digits5_domains=["mnist", "svhn", "usps", "synthdigits", "mnist_m"],
                digits5_train_fraction=1.0,
                digits5_train_samples_per_domain=20,
                digits5_train_subset="random",
                digits5_balance_train=True,
                digits5_balance_test=True,
                prototype_samples=2,
            )

            grouped_bundle = build_dataset_bundle(config, seed=9)
            self.assertEqual([len(client.train_dataset) for client in grouped_bundle.clients], [5] * 20)
            grouped = apply_client_placement(grouped_bundle, "domain_clustered", seed=9)
            grouped_domains = [entry["domain"] for entry in grouped["positions"]]
            self.assertEqual(grouped_domains[:4], ["mnist"] * 4)
            self.assertAlmostEqual(grouped["same_type_ring_fraction"], 0.75)

            alternating_bundle = build_dataset_bundle(config, seed=9)
            alternating = apply_client_placement(alternating_bundle, "domain_alternating", seed=9)
            alternating_domains = [entry["domain"] for entry in alternating["positions"]]
            self.assertEqual(
                alternating_domains[:5],
                ["mnist", "svhn", "usps", "synthdigits", "mnist_m"],
            )
            self.assertEqual(alternating["same_type_ring_fraction"], 0.0)


if __name__ == "__main__":
    unittest.main()
