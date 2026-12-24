"""Small regression checks for run discovery, plotting and documentation examples."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from dsgd_research.config import load_config
from dsgd_research.runner import _resolved_experiment_name
from scripts import plot_paper_figures as plots
from scripts.check_digits5 import domain_available

ROOT = Path(__file__).resolve().parents[1]


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def add_run(self, name, loss):
        target = self.root / name / "seed_1"
        target.mkdir(parents=True)
        config = {
            "experiment_name": name,
            "dataset": {"name": "synthetic"},
            "method": "dsgd",
            "topology": {"name": "ring"},
        }
        (target / "run_config.json").write_text(json.dumps(config))
        (target / "metrics_round.csv").write_text(f"round,train_loss\n1,{loss}\n")
        (target / "metrics_client_final.csv").write_text("client_id,test_acc\n0,0.9\n")

    def plot(self, *options):
        args = ["plot", "--outputs-root", str(self.root), "--figures-root", str(self.root / "figs")]
        with patch.object(sys, "argv", args + list(options)):
            plots.main()

    def test_demo_and_paper_runs_are_disjoint(self):
        self.add_run("smoke_synthetic", 0.75)
        with self.assertRaisesRegex(SystemExit, "No non-smoke"):
            self.plot()
        self.add_run("s1_synthetic_convergence", 0.25)
        out = self.root / "figs" / "f1_synthetic_train_loss.csv"
        with patch.object(plots, "save_figure", side_effect=lambda fig, path: plots.plt.close(fig)):
            self.plot("--figures", "f1")
            self.assertEqual(pd.read_csv(out)["mean"].tolist(), [0.25])
            self.plot("--demo", "--figures", "f1")
            self.assertEqual(pd.read_csv(out)["mean"].tolist(), [0.75])

    def test_missing_f1_does_not_use_other_synthetic_runs(self):
        self.add_run("s2_synthetic_clustered", 0.5)
        with self.assertRaisesRegex(SystemExit, "No matching figures"):
            self.plot("--figures", "f1")

    def test_explicit_manifest_cannot_use_smoke_or_substitute_another_run(self):
        self.add_run("smoke_synthetic", 0.75)
        self.add_run("s1_synthetic_convergence", 0.25)
        manifest = self.root / "manifest.json"
        for name in ("missing", "smoke_synthetic"):
            manifest.write_text(json.dumps({"f1": [str(self.root / name)]}))
            with self.assertRaisesRegex(SystemExit, "missing or incompatible"):
                self.plot("--manifest", str(manifest))

    def test_example_manifest_matches_runner_paths(self):
        manifest = plots.load_manifest("configs/paper_figures_manifest.example.json")
        for path in {path for roots in manifest.values() for path in roots}:
            name, *options = Path(path).name.split("__")
            config = load_config(str(ROOT / "configs" / f"{name}.json"))
            topology = dict(option.split("-", 1) for option in options)["topology"]
            config.topology.name = topology
            self.assertEqual(path, f"outputs/{_resolved_experiment_name(config)}")

    def test_digits5_checks_custom_root_for_images_and_partitioned_pickles(self):
        base = self.root / "custom root"
        domain = base / "data/digits/MNIST_M"
        (domain / "partitions").mkdir(parents=True)
        (domain / "test.pkl").touch()
        self.assertFalse(domain_available("mnist_m", base))
        (domain / "partitions" / "train_part0.pkl").touch()
        self.assertTrue(domain_available("mnist_m", base))
        image_dir = base / "digits5/synthdigits"
        (image_dir / "train").mkdir(parents=True)
        self.assertFalse(domain_available("synthdigits", base))
        (image_dir / "test").mkdir()
        self.assertTrue(domain_available("synthdigits", base))
