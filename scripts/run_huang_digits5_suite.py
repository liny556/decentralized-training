from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOPOLOGIES = ("all", "exponential", "meshgrid", "star", "ring")


@dataclass(frozen=True)
class Task:
    config_path: Path
    client_order: str
    method: str
    topology: str
    seed: int
    rounds: int

    @property
    def name(self) -> str:
        return f"digits5__{self.method}__{self.topology}__{self.client_order}__seed-{self.seed}"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Huang-style Digits-5 decentralized suite.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--jobs", type=int, default=2, help="Concurrent GPU processes.")
    parser.add_argument("--rounds", type=int, default=None, help="Optional smoke-test override.")
    parser.add_argument("--data-path", default="./data")
    parser.add_argument("--output-root", default="outputs_huang_digits5")
    parser.add_argument("--figures-root", default="figures_huang_digits5")
    parser.add_argument("--no-resume", action="store_true", help="Rerun completed tasks.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_tasks(seeds: List[int], rounds_override: int | None) -> List[Task]:
    random_path = PROJECT_ROOT / "configs" / "huang_digits5_ring_random.json"
    similar_path = PROJECT_ROOT / "configs" / "huang_digits5_ring_similar.json"
    random_config = _load_config(random_path)
    rounds = rounds_override or int(random_config["training"]["rounds"])
    tasks = []
    for seed in seeds:
        for method, topology in (("local", "single"), ("fedavg", "fedavg")):
            tasks.append(Task(random_path, "random", method, topology, seed, rounds))
        for topology in TOPOLOGIES:
            tasks.append(Task(random_path, "random", "dsgd", topology, seed, rounds))
        tasks.append(
            Task(similar_path, "feature_similarity_greedy", "dsgd", "ring", seed, rounds)
        )
    return tasks


def _resolved_root(path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _is_complete(task: Task, output_root: Path) -> bool:
    expected = _load_config(task.config_path)
    dataset_keys = (
        "name",
        "num_clients",
        "partition",
        "clients_per_domain",
        "image_size",
        "digits5_domains",
        "digits5_train_fraction",
        "digits5_balance_train",
        "digits5_balance_test",
        "digits5_max_test_samples_per_domain",
        "normalize",
        "similarity_source",
        "client_order",
    )
    training_keys = (
        "local_epochs",
        "batch_size",
        "optimizer",
        "lr",
        "momentum",
        "weight_decay",
        "scheduler",
        "communication_interval",
        "dsgd_update_order",
        "full_participation",
        "track_all_topology_reference",
    )
    for config_path in output_root.glob(f"*/seed_{task.seed}/run_config.json"):
        try:
            config = _load_config(config_path)
        except (OSError, json.JSONDecodeError):
            continue
        effective_topology = config.get("topology", {}).get("name")
        if task.method == "local":
            effective_topology = "single"
        elif task.method == "fedavg":
            effective_topology = "fedavg"
        actual_dataset = config.get("dataset", {})
        actual_training = config.get("training", {})
        expected_dataset = expected.get("dataset", {})
        expected_training = expected.get("training", {})
        dataset_matches = all(
            key not in expected_dataset or actual_dataset.get(key) == expected_dataset[key]
            for key in dataset_keys
        )
        training_matches = all(
            key not in expected_training or actual_training.get(key) == expected_training[key]
            for key in training_keys
        )
        matches = (
            config.get("experiment_name") == expected.get("experiment_name")
            and config.get("seed") == task.seed
            and config.get("method") == task.method
            and dataset_matches
            and training_matches
            and config.get("model", {}).get("name") == expected.get("model", {}).get("name")
            and effective_topology == task.topology
            and config.get("training", {}).get("rounds") == task.rounds
        )
        if matches:
            seed_dir = config_path.parent
            if (seed_dir / "metrics_round.csv").exists() and (
                seed_dir / "metrics_client_final.csv"
            ).exists():
                return True
    return False


def _command(task: Task, args: argparse.Namespace) -> List[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "run_experiment.py"),
        "--config",
        str(task.config_path),
        "--seed",
        str(task.seed),
        "--method",
        task.method,
        "--rounds",
        str(task.rounds),
        "--data-path",
        args.data_path,
        "--output-root",
        args.output_root,
    ]
    if task.method == "dsgd":
        command.extend(["--topology", task.topology])
    return command


def _run_task(task: Task, args: argparse.Namespace, logs_root: Path) -> tuple[Task, float]:
    log_path = logs_root / f"{task.name}.log"
    start = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            _command(task, args),
            cwd=PROJECT_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    elapsed = time.monotonic() - start
    if result.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        raise RuntimeError(f"{task.name} failed; see {log_path}\n{tail}")
    return task, elapsed


def main() -> None:
    args = _parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs must be at least 1")
    tasks = _build_tasks(args.seeds, args.rounds)
    output_root = _resolved_root(args.output_root)
    logs_root = output_root / "logs"
    logs_root.mkdir(parents=True, exist_ok=True)

    pending = []
    for task in tasks:
        if not args.no_resume and _is_complete(task, output_root):
            print(f"[skip] {task.name}")
        else:
            pending.append(task)
            print(f"[queue] {task.name}")
    print(f"[suite] total={len(tasks)} pending={len(pending)} jobs={args.jobs}")
    if args.dry_run:
        return

    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(_run_task, task, args, logs_root): task for task in pending}
        for future in as_completed(futures):
            task = futures[future]
            try:
                _, elapsed = future.result()
                print(f"[done] {task.name} ({elapsed / 60:.1f} min)", flush=True)
            except Exception as error:
                failures.append(str(error))
                print(f"[failed] {task.name}: {error}", file=sys.stderr, flush=True)
    if failures:
        raise SystemExit("\n\n".join(failures))

    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "plot_huang_digits5.py"),
            "--outputs-root",
            args.output_root,
            "--figures-root",
            args.figures_root,
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
