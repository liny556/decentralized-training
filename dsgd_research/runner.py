from __future__ import annotations

import csv
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR, StepLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import ExperimentConfig
from .datasets import DatasetBundle, build_dataset_bundle
from .metrics import ClientEvalResult, aggregate_client_results, evaluate_model
from .models import build_model
from .topology import TopologyInfo, build_topology, save_topology, topology_similarity_score
from .utils import (
    clone_state_dict,
    consensus_gap,
    ensure_dir,
    mean_state_norm,
    resolve_device,
    resolve_project_path,
    set_seed,
    write_json,
)


class ClientTrainer:
    def __init__(self, client_id, model, optimizer, scheduler, train_loader, test_dataset) -> None:
        self.client_id = client_id
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.test_dataset = test_dataset


def _slug_value(value) -> str:
    text = str(value).strip().lower()
    chars = []
    for char in text:
        if char.isalnum() or char in {"-", "_", "."}:
            chars.append(char)
        else:
            chars.append("-")
    slug = "".join(chars).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug or "na"


def _effective_topology_name(config: ExperimentConfig) -> str:
    if config.method == "local":
        return "single"
    if config.method == "fedavg":
        return "fedavg"
    return config.topology.name


def _resolved_experiment_name(config: ExperimentConfig) -> str:
    dataset = config.dataset
    parts = [
        config.experiment_name,
        f"method-{_slug_value(config.method)}",
        f"topology-{_slug_value(_effective_topology_name(config))}",
    ]
    if dataset.partition == "dirichlet":
        parts.append(f"alpha-{_slug_value(dataset.dirichlet_alpha)}")
    elif dataset.partition == "pathological" and dataset.name.lower() != "synthetic":
        parts.append(f"cpc-{_slug_value(dataset.classes_per_client)}")
    if dataset.name.lower() == "synthetic":
        parts.append(f"layout-{_slug_value(dataset.signal_layout)}")
    if config.method == "similarity_dsgd":
        parts.append(f"simref-{_slug_value(config.topology.similarity_reference)}")
        if config.topology.similarity_knn is not None:
            parts.append(f"simknn-{_slug_value(config.topology.similarity_knn)}")
    if config.training.communication_interval != 1:
        parts.append(f"comm-{_slug_value(config.training.communication_interval)}")
    return "__".join(parts)


def _status(message: str, *, enabled: bool = True) -> None:
    if enabled:
        tqdm.write(message)


def _create_optimizer(model, config):
    if config.optimizer.lower() != "sgd":
        raise ValueError("Only SGD is currently implemented.")
    return SGD(
        model.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )


def _create_scheduler(optimizer, config):
    schedule = config.scheduler.lower()
    if schedule == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(config.rounds, 1))
    if schedule == "step":
        return StepLR(optimizer, step_size=max(config.rounds // 3, 1), gamma=config.gamma)
    if schedule == "multistep":
        return MultiStepLR(optimizer, milestones=config.step_milestones, gamma=config.gamma)
    if schedule == "none":
        return None
    raise ValueError(f"Unsupported scheduler: {config.scheduler}")


def _train_on_batch(model, batch, optimizer, loss_name, device) -> float:
    model.train()
    optimizer.zero_grad()
    inputs, targets = batch
    inputs = inputs.to(device)
    if loss_name == "bce":
        targets = targets.float().to(device)
        logits = model(inputs).view(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    else:
        targets = targets.long().to(device)
        logits = model(inputs)
        loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def _round_robin_batches(loaders: List[DataLoader]):
    iterators = [iter(loader) for loader in loaders]
    active = [True] * len(iterators)
    remaining = sum(active)
    while remaining > 0:
        for idx, iterator in enumerate(iterators):
            if not active[idx]:
                continue
            try:
                yield idx, next(iterator)
            except StopIteration:
                active[idx] = False
                remaining -= 1


def _gossip_mix(trainers: List[ClientTrainer], topology: TopologyInfo) -> None:
    state_dicts = [clone_state_dict(trainer.model) for trainer in trainers]
    n = len(trainers)
    new_states: List[dict] = [{} for _ in trainers]
    for key in state_dicts[0]:
        stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)  # [N, *shape]
        w = topology.matrix.to(stacked.device)
        mixed = (w @ stacked.view(n, -1)).view(stacked.shape)  # [N, *shape]
        orig_dtype = state_dicts[0][key].dtype
        for i in range(n):
            new_states[i][key] = mixed[i].to(orig_dtype)
    for trainer, ns in zip(trainers, new_states):
        trainer.model.load_state_dict(ns)


def _fedavg_broadcast(trainers: List[ClientTrainer], weights: List[int]) -> None:
    state_dicts = [clone_state_dict(trainer.model) for trainer in trainers]
    total = float(sum(weights))
    averaged = {}
    for key in state_dicts[0]:
        value = None
        for weight, state in zip(weights, state_dicts):
            contribution = state[key] * (weight / total)
            value = contribution if value is None else value + contribution
        averaged[key] = value
    for trainer in trainers:
        trainer.model.load_state_dict(averaged)


def _parameter_distance(models_a, models_b) -> float:
    total = 0.0
    count = 0
    for model_a, model_b in zip(models_a, models_b):
        vec_a = torch.cat([p.detach().flatten() for p in model_a.parameters()])
        vec_b = torch.cat([p.detach().flatten().to(vec_a.device) for p in model_b.parameters()])
        total += (vec_a - vec_b).norm(p=2).item()
        count += 1
    return total / max(count, 1)


def _build_trainers(config: ExperimentConfig, bundle: DatasetBundle, device: torch.device, base_state) -> List[ClientTrainer]:
    trainers = []
    for client in bundle.clients:
        model = build_model(
            config.model.name,
            num_classes=config.model.num_classes if bundle.loss_name != "bce" else 1,
            in_channels=bundle.in_channels,
            hidden_channels=config.model.hidden_channels,
            dimension=config.dataset.dimension,
            width=config.model.width or config.dataset.width,
        )
        model.load_state_dict(base_state)
        model.to(device)
        optimizer = _create_optimizer(model, config.training)
        scheduler = _create_scheduler(optimizer, config.training)
        train_loader = DataLoader(
            client.train_dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=config.training.num_workers,
            pin_memory=config.training.pin_memory,
        )
        trainers.append(ClientTrainer(client.client_id, model, optimizer, scheduler, train_loader, client.test_dataset))
    return trainers


def _run_synchronized_local_steps(
    trainers: List[ClientTrainer],
    local_epochs: int,
    communication_interval: int,
    loss_name: str,
    device: torch.device,
    topology: TopologyInfo | None,
    round_idx: int,
    total_rounds: int,
    show_progress: bool,
) -> List[float]:
    round_losses = []
    local_steps = 0
    max_batches = max(len(trainer.train_loader) for trainer in trainers)
    progress = tqdm(
        total=local_epochs * max_batches,
        desc=f"Train {round_idx}/{total_rounds}",
        leave=False,
        dynamic_ncols=True,
        disable=not show_progress,
    )
    for _ in range(local_epochs):
        iterators = [iter(trainer.train_loader) for trainer in trainers]
        active = [True] * len(trainers)
        while any(active):
            progressed = False
            for idx, iterator in enumerate(iterators):
                if not active[idx]:
                    continue
                try:
                    batch = next(iterator)
                except StopIteration:
                    active[idx] = False
                    continue
                round_losses.append(_train_on_batch(trainers[idx].model, batch, trainers[idx].optimizer, loss_name, device))
                progressed = True
            if not progressed:
                break
            local_steps += 1
            progress.update(1)
            if topology is not None and local_steps % communication_interval == 0:
                _gossip_mix(trainers, topology)
    if topology is not None and local_steps % communication_interval != 0:
        _gossip_mix(trainers, topology)
    progress.close()
    return round_losses


def _evaluate_all(
    trainers: List[ClientTrainer],
    bundle: DatasetBundle,
    batch_size: int,
    device: torch.device,
    round_idx: int,
    total_rounds: int,
    show_progress: bool,
) -> List[ClientEvalResult]:
    results = []
    progress = tqdm(
        list(zip(trainers, bundle.clients)),
        desc=f"Eval  {round_idx}/{total_rounds}",
        leave=False,
        dynamic_ncols=True,
        disable=not show_progress,
    )
    for trainer, client in progress:
        train_eval = evaluate_model(trainer.model, client.train_dataset, bundle.loss_name, batch_size, device)
        test_eval = evaluate_model(trainer.model, client.test_dataset, bundle.loss_name, batch_size, device)
        results.append(
            ClientEvalResult(
                client_id=trainer.client_id,
                train_loss=train_eval["loss"],
                train_acc=train_eval["acc"],
                test_loss=test_eval["loss"],
                test_acc=test_eval["acc"],
            )
        )
    progress.close()
    return results


def run_experiment(config: ExperimentConfig) -> Path:
    set_seed(config.seed)
    device = resolve_device(config.device)
    bundle = build_dataset_bundle(config.dataset, config.seed)
    config.model.num_classes = bundle.num_classes
    resolved_experiment_name = _resolved_experiment_name(config)
    output_dir = ensure_dir(resolve_project_path(config.logging.output_root) / resolved_experiment_name / f"seed_{config.seed}")

    prototypes = torch.stack([client.prototype for client in bundle.clients], dim=0)
    topology = build_topology(
        name=config.topology.name if config.method != "local" else "single",
        size=len(bundle.clients),
        prototypes=prototypes,
        similarity_reference=config.topology.similarity_reference,
        similarity_knn=config.topology.similarity_knn,
    )
    if config.logging.save_topology:
        save_topology(output_dir / "topology.csv", topology)

    run_config = config.to_dict()
    run_config["resolved_experiment_name"] = resolved_experiment_name
    run_config["topology"]["lambda2"] = topology.lambda2
    run_config["topology"]["spectral_gap"] = topology.spectral_gap
    write_json(output_dir / "run_config.json", run_config)
    _status(
        (
            f"[setup] experiment={config.experiment_name} resolved={resolved_experiment_name} seed={config.seed} "
            f"method={config.method} dataset={config.dataset.name} device={device} "
            f"clients={len(bundle.clients)} rounds={config.training.rounds} "
            f"topology={topology.name} lambda2={topology.lambda2:.6f} "
            f"output={output_dir}"
        ),
        enabled=config.logging.print_metrics,
    )

    if config.logging.save_splits:
        split_payload = {
            str(client.client_id): {
                "domain": client.metadata.get("domain"),
                "class_hist": client.metadata.get("class_hist"),
                "train_size": client.metadata.get("train_size"),
                "test_size": client.metadata.get("test_size"),
                "train_indices": client.train_indices,
                "test_indices": client.test_indices,
            }
            for client in bundle.clients
        }
        write_json(output_dir / "client_splits.json", split_payload)

    base_model = build_model(
        config.model.name,
        num_classes=config.model.num_classes if bundle.loss_name != "bce" else 1,
        in_channels=bundle.in_channels,
        hidden_channels=config.model.hidden_channels,
        dimension=config.dataset.dimension,
        width=config.model.width or config.dataset.width,
    )
    base_state = deepcopy(base_model.state_dict())

    trainers = _build_trainers(config, bundle, device, base_state)
    reference_trainers = None
    reference_topology = None
    if config.method in {"dsgd", "similarity_dsgd"} and config.topology.name != "all":
        reference_config = deepcopy(config)
        reference_config.method = "dsgd"
        reference_config.topology.name = "all"
        reference_trainers = _build_trainers(reference_config, bundle, device, base_state)
        reference_topology = build_topology("all", len(bundle.clients))

    similarity = bundle.exact_similarity
    if similarity is None:
        normalized = torch.nn.functional.normalize(prototypes.float(), dim=1)
        similarity = normalized @ normalized.t()
    chi_horizon = config.topology.chi_horizon or config.training.rounds
    chi_hat = topology_similarity_score(topology.matrix, similarity, chi_horizon)
    neighbor_similarity = ((topology.matrix > 0).float() * similarity).sum(dim=1) / (topology.matrix > 0).float().sum(dim=1).clamp_min(1.0)

    round_rows: List[Dict] = []
    best_mean_test_acc = -1.0
    best_round = 0
    best_metrics = {}
    sample_sizes = [len(client.train_dataset) for client in bundle.clients]
    round_progress = tqdm(
        range(1, config.training.rounds + 1),
        desc="Rounds",
        leave=True,
        dynamic_ncols=True,
        disable=not config.logging.show_progress,
    )

    for round_idx in round_progress:
        if config.method == "fedavg":
            round_losses = _run_synchronized_local_steps(
                trainers,
                local_epochs=config.training.local_epochs,
                communication_interval=config.training.communication_interval,
                loss_name=bundle.loss_name,
                device=device,
                topology=None,
                round_idx=round_idx,
                total_rounds=config.training.rounds,
                show_progress=config.logging.show_progress,
            )
            _fedavg_broadcast(trainers, sample_sizes)
        else:
            if config.method in {"dsgd", "similarity_dsgd"}:
                round_losses = _run_synchronized_local_steps(
                    trainers,
                    local_epochs=config.training.local_epochs,
                    communication_interval=config.training.communication_interval,
                    loss_name=bundle.loss_name,
                    device=device,
                    topology=topology,
                    round_idx=round_idx,
                    total_rounds=config.training.rounds,
                    show_progress=config.logging.show_progress,
                )
            else:
                round_losses = _run_synchronized_local_steps(
                    trainers,
                    local_epochs=config.training.local_epochs,
                    communication_interval=config.training.communication_interval,
                    loss_name=bundle.loss_name,
                    device=device,
                    topology=None,
                    round_idx=round_idx,
                    total_rounds=config.training.rounds,
                    show_progress=config.logging.show_progress,
                )

        if reference_trainers is not None:
            _run_synchronized_local_steps(
                reference_trainers,
                local_epochs=config.training.local_epochs,
                communication_interval=config.training.communication_interval,
                loss_name=bundle.loss_name,
                device=device,
                topology=reference_topology,
                round_idx=round_idx,
                total_rounds=config.training.rounds,
                show_progress=False,
            )

        for trainer in trainers:
            if trainer.scheduler is not None:
                trainer.scheduler.step()
        if reference_trainers is not None:
            for trainer in reference_trainers:
                if trainer.scheduler is not None:
                    trainer.scheduler.step()

        if round_idx % config.training.eval_every != 0 and round_idx != config.training.rounds:
            if config.logging.show_progress:
                round_progress.set_postfix(
                    train_loss=f"{(sum(round_losses) / max(len(round_losses), 1)):.4f}",
                    eval="skip",
                )
            continue

        results = _evaluate_all(
            trainers,
            bundle,
            config.training.batch_size,
            device,
            round_idx=round_idx,
            total_rounds=config.training.rounds,
            show_progress=config.logging.show_progress,
        )
        metrics = aggregate_client_results(results)
        row = {
            "round": round_idx,
            "train_loss": metrics["mean_train_loss"],
            "mean_test_acc": metrics["mean_test_acc"],
            "worst_client_acc": metrics["worst_client_acc"],
            "client_acc_std": metrics["client_acc_std"],
            "consensus_gap": consensus_gap([trainer.model for trainer in trainers]),
            "mean_model_norm": mean_state_norm([trainer.model for trainer in trainers]),
            "mean_train_acc": metrics["mean_train_acc"],
            "mean_test_loss": metrics["mean_test_loss"],
        }
        if reference_trainers is not None:
            row["fedavg_gap_l2"] = _parameter_distance(
                [trainer.model for trainer in trainers],
                [trainer.model for trainer in reference_trainers],
            )
        else:
            row["fedavg_gap_l2"] = 0.0
        round_rows.append(row)
        if metrics["mean_test_acc"] > best_mean_test_acc:
            best_mean_test_acc = metrics["mean_test_acc"]
            best_round = round_idx
            best_metrics = row.copy()
        if config.logging.show_progress:
            round_progress.set_postfix(
                train_loss=f"{row['train_loss']:.4f}",
                test_acc=f"{row['mean_test_acc']:.4f}",
                gap=f"{row['consensus_gap']:.4f}",
            )
        _status(
            (
                f"[eval] round={round_idx}/{config.training.rounds} "
                f"train_loss={row['train_loss']:.4f} "
                f"test_acc={row['mean_test_acc']:.4f} "
                f"worst_acc={row['worst_client_acc']:.4f} "
                f"std={row['client_acc_std']:.4f} "
                f"consensus_gap={row['consensus_gap']:.4f} "
                f"fedavg_gap={row['fedavg_gap_l2']:.4f}"
            ),
            enabled=config.logging.print_metrics,
        )

    round_progress.close()

    _write_csv(output_dir / "metrics_round.csv", round_rows)
    final_results = _evaluate_all(
        trainers,
        bundle,
        config.training.batch_size,
        device,
        round_idx=config.training.rounds,
        total_rounds=config.training.rounds,
        show_progress=False,
    )
    final_rows = []
    eval_by_id = {item.client_id: item for item in final_results}
    for idx, client in enumerate(bundle.clients):
        stats = eval_by_id[client.client_id]
        final_rows.append(
            {
                "client_id": client.client_id,
                "train_acc": stats.train_acc,
                "test_acc": stats.test_acc,
                "train_loss": stats.train_loss,
                "test_loss": stats.test_loss,
                "domain": client.metadata.get("domain"),
                "class_stats": str(client.metadata.get("class_hist")),
                "train_size": client.metadata.get("train_size"),
                "test_size": client.metadata.get("test_size"),
                "degree": int(topology.degrees[idx]),
                "chi_hat": float(chi_hat[idx].item()),
                "neighbor_similarity": float(neighbor_similarity[idx].item()),
            }
        )
    _write_csv(output_dir / "metrics_client_final.csv", final_rows)

    if config.logging.save_best_metrics:
        write_json(
            output_dir / "summary.json",
            {
                "best_round": best_round,
                "best_mean_test_acc": best_mean_test_acc,
                "topology_lambda2": topology.lambda2,
                "spectral_gap": topology.spectral_gap,
                "best_metrics": best_metrics,
            },
        )
    _status(
        (
            f"[done] best_round={best_round} "
            f"best_mean_test_acc={best_mean_test_acc:.4f} "
            f"saved_to={output_dir}"
        ),
        enabled=config.logging.print_metrics,
    )
    return output_dir


def _write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
