from __future__ import annotations

import csv
import math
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
from .metrics import ClientEvalResult, aggregate_client_results, evaluate_loader, evaluate_model
from .models import build_model
from .placement import apply_client_placement
from .topology import (
    TopologyInfo,
    build_topology,
    save_topology,
    topology_signal_statistics,
    topology_similarity_score,
)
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
    if dataset.client_order != "identity":
        parts.append(f"order-{_slug_value(dataset.client_order)}")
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


_BATCH_NORM_TYPES = (
    torch.nn.BatchNorm1d,
    torch.nn.BatchNorm2d,
    torch.nn.BatchNorm3d,
    torch.nn.SyncBatchNorm,
)


def _set_batch_norm_eval(model) -> List[tuple[torch.nn.Module, bool]]:
    states = []
    for module in model.modules():
        if isinstance(module, _BATCH_NORM_TYPES):
            states.append((module, module.training))
            module.eval()
    return states


def _restore_module_training_states(states: List[tuple[torch.nn.Module, bool]]) -> None:
    for module, was_training in states:
        module.train(was_training)


def _train_on_batch(model, batch, optimizer, loss_name, device) -> float:
    model.train()
    optimizer.zero_grad()
    inputs, targets = batch
    inputs = inputs.to(device)
    bn_states = _set_batch_norm_eval(model) if inputs.shape[0] == 1 else []
    try:
        if loss_name == "bce":
            targets = targets.float().to(device)
            logits = model(inputs).view(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        else:
            targets = targets.long().to(device)
            logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(logits, targets)
    finally:
        _restore_module_training_states(bn_states)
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
    n = len(trainers)
    matrix_cpu = topology.matrix.detach().cpu()
    state_dicts = [trainer.model.state_dict() for trainer in trainers]
    row_supports = []
    for i in range(n):
        support = torch.nonzero(matrix_cpu[i], as_tuple=False).flatten().tolist()
        row_supports.append([(j, float(matrix_cpu[i, j])) for j in support])

    with torch.no_grad():
        for key in state_dicts[0]:
            sources = [sd[key].detach() for sd in state_dicts]
            sample = sources[0]

            if not torch.is_floating_point(sample):
                # Integer counters such as BatchNorm's num_batches_tracked are not
                # meaningfully averaged; keep the local value for each client.
                continue

            # Fast path for fully-connected averaging, which is common and much
            # cheaper than neighbor-wise sparse accumulation.
            if topology.name == "all":
                mean_value = torch.zeros_like(sample)
                for src in sources:
                    mean_value.add_(src, alpha=1.0 / n)
                for sd in state_dicts:
                    sd[key].copy_(mean_value)
                continue

            mixed_cpu = []
            for support in row_supports:
                mixed = torch.zeros_like(sample)
                for j, weight in support:
                    mixed.add_(sources[j], alpha=weight)
                mixed_cpu.append(mixed.cpu())
                del mixed

            for sd, value in zip(state_dicts, mixed_cpu):
                sd[key].copy_(value.to(sd[key].device, dtype=sd[key].dtype))


def _theory_gossip_mix(
    trainers: List[ClientTrainer],
    topology: TopologyInfo,
    pre_step_states: List[Dict[str, torch.Tensor]],
) -> None:
    """Apply the main.tex D-SGD update using gradients evaluated at W_k^t."""
    n = len(trainers)
    current_states = [trainer.model.state_dict() for trainer in trainers]

    if topology.name == "all":
        with torch.no_grad():
            for key, sample in pre_step_states[0].items():
                if not torch.is_floating_point(sample):
                    continue
                mean_pre_step = torch.zeros_like(sample)
                for state in pre_step_states:
                    mean_pre_step.add_(state[key], alpha=1.0 / n)
                for idx, state in enumerate(current_states):
                    target = state[key]
                    target.add_(mean_pre_step - pre_step_states[idx][key])
        return

    matrix_cache = {}
    with torch.no_grad():
        for key, sample in pre_step_states[0].items():
            if not torch.is_floating_point(sample):
                continue
            stacked_pre = torch.stack([state[key] for state in pre_step_states], dim=0)
            cache_key = (stacked_pre.device, stacked_pre.dtype)
            matrix = matrix_cache.get(cache_key)
            if matrix is None:
                matrix = topology.matrix.to(
                    device=stacked_pre.device,
                    dtype=stacked_pre.dtype,
                )
                matrix_cache[cache_key] = matrix
            mixed_pre = torch.mm(matrix, stacked_pre.reshape(n, -1)).reshape_as(stacked_pre)
            for idx, state in enumerate(current_states):
                state[key].add_(mixed_pre[idx] - stacked_pre[idx])


def _fedavg_broadcast(trainers: List[ClientTrainer], weights: List[int]) -> None:
    state_dicts = [clone_state_dict(trainer.model) for trainer in trainers]
    total = float(sum(weights))
    averaged = {}
    for key in state_dicts[0]:
        if not torch.is_floating_point(state_dicts[0][key]):
            averaged[key] = state_dicts[0][key].clone()
            continue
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


def _make_eval_loader(dataset, config, shuffle: bool = False, drop_last: bool = False) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=shuffle,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        drop_last=drop_last,
    )


def _has_batch_norm(model: torch.nn.Module) -> bool:
    return any(isinstance(module, _BATCH_NORM_TYPES) for module in model.modules())


def _build_average_model(models: List[torch.nn.Module], device: torch.device) -> torch.nn.Module:
    average_model = deepcopy(models[0]).to(device)
    parameter_keys = {name for name, _ in average_model.named_parameters()}
    source_states = [model.state_dict() for model in models]
    average_state = average_model.state_dict()

    with torch.no_grad():
        for key in parameter_keys:
            target = average_state[key]
            if not torch.is_floating_point(target):
                continue
            mean_value = torch.zeros_like(target, device=device)
            for state in source_states:
                mean_value.add_(state[key].detach().to(device=device, dtype=target.dtype), alpha=1.0 / len(source_states))
            target.copy_(mean_value)
    average_model.load_state_dict(average_state)
    return average_model


def _recalibrate_batch_norm(
    model: torch.nn.Module,
    bundle: DatasetBundle,
    config: ExperimentConfig,
    device: torch.device,
    max_batches: int = 10,
) -> None:
    if not _has_batch_norm(model) or len(bundle.global_train_dataset) < 2:
        return
    for module in model.modules():
        if isinstance(module, _BATCH_NORM_TYPES):
            module.reset_running_stats()

    was_training = model.training
    model.train()
    calibration_batch_size = max(config.training.batch_size, 2)
    loader = DataLoader(
        bundle.global_train_dataset,
        batch_size=calibration_batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        drop_last=len(bundle.global_train_dataset) > calibration_batch_size,
    )
    with torch.no_grad():
        for batch_idx, (inputs, _) in enumerate(loader):
            inputs = inputs.to(device)
            model(inputs)
            if batch_idx + 1 >= max_batches:
                break
    model.train(was_training)


def _evaluate_average_model(
    trainers: List[ClientTrainer],
    bundle: DatasetBundle,
    config: ExperimentConfig,
    device: torch.device,
    global_test_loader: DataLoader,
) -> Dict[str, float]:
    average_model = _build_average_model([trainer.model for trainer in trainers], device)
    _recalibrate_batch_norm(average_model, bundle, config, device)
    metrics = evaluate_loader(average_model, global_test_loader, bundle.loss_name, device)
    del average_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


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
            init_std=config.model.init_std,
        )
        model.load_state_dict(base_state)
        model.to(device)
        optimizer = _create_optimizer(model, config.training)
        scheduler = _create_scheduler(optimizer, config.training)
        loader_generator = torch.Generator()
        loader_generator.manual_seed(config.seed * 1_000_003 + client.client_id)
        train_loader = DataLoader(
            client.train_dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=config.training.num_workers,
            pin_memory=config.training.pin_memory,
            generator=loader_generator,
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
    update_order: str = "gradient_then_mix",
) -> List[float]:
    if update_order not in {"gradient_then_mix", "theory"}:
        raise ValueError(f"Unsupported D-SGD update order: {update_order}")
    if topology is not None and update_order == "theory" and communication_interval != 1:
        raise ValueError("The main.tex/theory D-SGD update assumes communication_interval=1.")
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
            pre_mix_states = (
                [clone_state_dict(trainer.model) for trainer in trainers]
                if topology is not None and update_order == "theory"
                else None
            )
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
                if update_order == "theory":
                    if pre_mix_states is None:
                        raise RuntimeError("Missing pre-step states for theory D-SGD update.")
                    _theory_gossip_mix(trainers, topology, pre_mix_states)
                else:
                    _gossip_mix(trainers, topology)
    if topology is not None and local_steps % communication_interval != 0:
        if update_order == "theory":
            raise ValueError("The main.tex/theory D-SGD update assumes communication_interval=1.")
        _gossip_mix(trainers, topology)
    progress.close()
    return round_losses


def _evaluate_all(
    trainers: List[ClientTrainer],
    bundle: DatasetBundle,
    config: ExperimentConfig,
    device: torch.device,
    round_idx: int,
    total_rounds: int,
    show_progress: bool,
) -> List[ClientEvalResult]:
    results = []
    global_test_loader = _make_eval_loader(bundle.global_test_dataset, config)
    progress = tqdm(
        list(zip(trainers, bundle.clients)),
        desc=f"Eval  {round_idx}/{total_rounds}",
        leave=False,
        dynamic_ncols=True,
        disable=not show_progress,
    )
    for trainer, client in progress:
        train_eval = evaluate_model(trainer.model, client.train_dataset, bundle.loss_name, config.training.batch_size, device)
        global_test_eval = evaluate_loader(trainer.model, global_test_loader, bundle.loss_name, device)
        personalized_test_eval = evaluate_model(
            trainer.model,
            client.test_dataset,
            bundle.loss_name,
            config.training.batch_size,
            device,
        )
        results.append(
            ClientEvalResult(
                client_id=trainer.client_id,
                train_loss=train_eval["loss"],
                train_acc=train_eval["acc"],
                global_test_loss=global_test_eval["loss"],
                global_test_acc=global_test_eval["acc"],
                personalized_test_loss=personalized_test_eval["loss"],
                personalized_test_acc=personalized_test_eval["acc"],
            )
        )
    progress.close()
    return results


def _should_evaluate(config: ExperimentConfig, round_idx: int) -> bool:
    if round_idx == config.training.rounds:
        return True
    if config.training.eval_rounds:
        return round_idx in config.training.eval_rounds
    return round_idx % config.training.eval_every == 0


def _evaluation_horizons(config: ExperimentConfig) -> List[int]:
    if config.training.eval_rounds:
        horizons = config.training.eval_rounds
    else:
        horizons = list(
            range(config.training.eval_every, config.training.rounds + 1, config.training.eval_every)
        )
    selected = {horizon for horizon in horizons if 0 < horizon <= config.training.rounds}
    return sorted(selected | {config.training.rounds})


def _same_signal_type_matrix(bundle: DatasetBundle) -> tuple[List[str], torch.Tensor] | None:
    signal_types = []
    for client in bundle.clients:
        signal_type = client.metadata.get("signal_class", client.metadata.get("domain"))
        if signal_type is None:
            return None
        signal_types.append(str(signal_type))
    same_type = torch.tensor(
        [[left == right for right in signal_types] for left in signal_types],
        dtype=torch.float32,
    )
    return signal_types, same_type


def _topology_factor_rows(
    bundle: DatasetBundle,
    topology: TopologyInfo,
    config: ExperimentConfig,
) -> List[Dict]:
    type_information = _same_signal_type_matrix(bundle)
    if type_information is None:
        return []
    signal_types, same_type = type_information
    rows = []
    for horizon in _evaluation_horizons(config):
        signal_exposure, diffusion_energy, topology_factor = topology_signal_statistics(
            topology.matrix,
            same_type,
            horizon,
        )
        for position, client in enumerate(bundle.clients):
            rows.append(
                {
                    "horizon": horizon,
                    "topology_position": position,
                    "client_id": client.client_id,
                    "signal_type": signal_types[position],
                    "signal_exposure": float(signal_exposure[position].item()),
                    "diffusion_energy": float(diffusion_energy[position].item()),
                    "topology_factor": float(topology_factor[position].item()),
                }
            )
    return rows


def run_experiment(config: ExperimentConfig) -> Path:
    set_seed(config.seed, deterministic=config.training.deterministic)
    device = resolve_device(config.device)
    bundle = build_dataset_bundle(config.dataset, config.seed)
    config.model.num_classes = bundle.num_classes
    resolved_experiment_name = _resolved_experiment_name(config)
    output_dir = ensure_dir(resolve_project_path(config.logging.output_root) / resolved_experiment_name / f"seed_{config.seed}")

    placement = apply_client_placement(bundle, config.dataset.client_order, config.seed)
    write_json(output_dir / "client_order.json", placement)

    prototypes = torch.stack([client.prototype for client in bundle.clients], dim=0)
    if config.method == "local":
        effective_topology_name = "single"
    elif config.method == "fedavg":
        effective_topology_name = "all"
    else:
        effective_topology_name = config.topology.name
    topology = build_topology(
        name=effective_topology_name,
        size=len(bundle.clients),
        prototypes=prototypes,
        similarity_reference=config.topology.similarity_reference,
        similarity_knn=config.topology.similarity_knn,
    )
    if config.logging.save_topology:
        save_topology(output_dir / "topology.csv", topology)

    topology_factor_rows = _topology_factor_rows(bundle, topology, config)
    if topology_factor_rows:
        _write_csv(output_dir / "topology_factor.csv", topology_factor_rows)

    run_config = config.to_dict()
    run_config["resolved_experiment_name"] = resolved_experiment_name
    run_config["client_placement"] = placement
    run_config["topology"]["effective_name"] = topology.name
    run_config["topology"]["lambda2"] = topology.lambda2
    run_config["topology"]["spectral_gap"] = topology.spectral_gap
    if topology_factor_rows:
        final_horizon = max(row["horizon"] for row in topology_factor_rows)
        final_factors = [
            row for row in topology_factor_rows if row["horizon"] == final_horizon
        ]
        run_config["topology_factor"] = {
            "signal_type": (
                "domain" if config.dataset.name.lower() == "digits5" else "signal_class"
            ),
            "horizon": final_horizon,
            "mean_signal_exposure": sum(row["signal_exposure"] for row in final_factors)
            / len(final_factors),
            "mean_diffusion_energy": sum(row["diffusion_energy"] for row in final_factors)
            / len(final_factors),
            "mean_topology_factor": sum(row["topology_factor"] for row in final_factors)
            / len(final_factors),
        }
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
                "topology_position": client.metadata.get("topology_position"),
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
        init_std=config.model.init_std,
    )
    base_state = deepcopy(base_model.state_dict())

    trainers = _build_trainers(config, bundle, device, base_state)
    reference_trainers = None
    reference_topology = None
    if (
        config.training.track_all_topology_reference
        and config.method in {"dsgd", "similarity_dsgd"}
        and config.topology.name != "all"
    ):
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
    chi_ideal = similarity.sum(dim=1)
    chi_topo_normalized = (len(bundle.clients) / max(float(chi_horizon), 1.0)) * chi_hat
    spectral_gap_safe = max(float(topology.spectral_gap), 1e-12)
    theory_error_proxy = torch.full_like(chi_hat, float("nan"))
    if config.dataset.name.lower() == "synthetic":
        k_clients = max(len(bundle.clients), 1)
        n_bar = max(float(config.dataset.train_size), 1.0)
        width = max(float(config.model.width or config.dataset.width), 1.0)
        dimension = max(float(config.dataset.dimension), 1.0)
        sigma_p = max(float(config.dataset.noise_std), 1e-12)
        mu_norm = float(config.dataset.signal_norm)
        denom = (
            k_clients * (sigma_p**4) * dimension
            + (config.training.lr**2)
            * (k_clients**2)
            * (sigma_p**8)
            * (dimension**3)
            / max(n_bar * width * (spectral_gap_safe**2), 1e-12)
        )
        exponent = n_bar * (chi_hat.float() ** 2) * (mu_norm**4) / max(denom, 1e-12)
        theory_error_proxy = torch.exp(-torch.clamp(exponent, max=80.0))
    neighbor_mask = topology.matrix > 0
    neighbor_mask.fill_diagonal_(False)
    neighbor_similarity = (neighbor_mask.float() * similarity).sum(dim=1) / neighbor_mask.float().sum(dim=1).clamp_min(1.0)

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
                update_order=config.training.dsgd_update_order,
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
                    update_order=config.training.dsgd_update_order,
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
                    update_order=config.training.dsgd_update_order,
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
                update_order=config.training.dsgd_update_order,
            )

        for trainer in trainers:
            if trainer.scheduler is not None:
                trainer.scheduler.step()
        if reference_trainers is not None:
            for trainer in reference_trainers:
                if trainer.scheduler is not None:
                    trainer.scheduler.step()

        if not _should_evaluate(config, round_idx):
            if config.logging.show_progress:
                round_progress.set_postfix(
                    train_loss=f"{(sum(round_losses) / max(len(round_losses), 1)):.4f}",
                    eval="skip",
                )
            continue

        results = _evaluate_all(
            trainers,
            bundle,
            config,
            device,
            round_idx=round_idx,
            total_rounds=config.training.rounds,
            show_progress=config.logging.show_progress,
        )
        metrics = aggregate_client_results(results)
        avg_model_eval = _evaluate_average_model(
            trainers,
            bundle,
            config,
            device,
            _make_eval_loader(bundle.global_test_dataset, config),
        )
        row = {
            "round": round_idx,
            "train_loss": metrics["mean_train_loss"],
            "mean_test_acc": metrics["mean_test_acc"],
            "worst_client_acc": metrics["worst_client_acc"],
            "client_acc_std": metrics["client_acc_std"],
            "mean_global_test_acc": metrics["mean_global_test_acc"],
            "worst_global_test_acc": metrics["worst_global_test_acc"],
            "global_client_acc_std": metrics["global_client_acc_std"],
            "mean_global_test_loss": metrics["mean_global_test_loss"],
            "avg_model_global_test_acc": avg_model_eval["acc"],
            "avg_model_global_test_loss": avg_model_eval["loss"],
            "personalized_mean_test_acc": metrics["personalized_mean_test_acc"],
            "personalized_worst_client_acc": metrics["personalized_worst_client_acc"],
            "personalized_client_acc_std": metrics["personalized_client_acc_std"],
            "personalized_mean_test_loss": metrics["personalized_mean_test_loss"],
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
                global_acc=f"{row['mean_global_test_acc']:.4f}",
                avg_acc=f"{row['avg_model_global_test_acc']:.4f}",
                gap=f"{row['consensus_gap']:.4f}",
            )
        _status(
            (
                f"[eval] round={round_idx}/{config.training.rounds} "
                f"train_loss={row['train_loss']:.4f} "
                f"global_acc={row['mean_global_test_acc']:.4f} "
                f"avg_model_acc={row['avg_model_global_test_acc']:.4f} "
                f"personalized_acc={row['personalized_mean_test_acc']:.4f} "
                f"worst_global_acc={row['worst_global_test_acc']:.4f} "
                f"global_std={row['global_client_acc_std']:.4f} "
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
        config,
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
                "topology_position": client.metadata.get("topology_position"),
                "train_acc": stats.train_acc,
                "train_loss": stats.train_loss,
                "global_test_acc": stats.global_test_acc,
                "global_test_loss": stats.global_test_loss,
                "personalized_test_acc": stats.personalized_test_acc,
                "personalized_test_loss": stats.personalized_test_loss,
                "test_acc": stats.global_test_acc,
                "test_loss": stats.global_test_loss,
                "domain": client.metadata.get("domain"),
                "class_stats": str(client.metadata.get("class_hist")),
                "train_size": client.metadata.get("train_size"),
                "test_size": client.metadata.get("test_size"),
                "degree": int(topology.degrees[idx]),
                "chi_hat": float(chi_hat[idx].item()),
                "chi_topo": float(chi_hat[idx].item()),
                "chi_ideal": float(chi_ideal[idx].item()),
                "chi_topo_normalized": float(chi_topo_normalized[idx].item()),
                "neighbor_similarity": float(neighbor_similarity[idx].item()),
                "lambda2": float(topology.lambda2),
                "spectral_gap": float(topology.spectral_gap),
                "mixing_time_proxy": float(1.0 / spectral_gap_safe),
                "theory_error_proxy": float(theory_error_proxy[idx].item()),
            }
        )
    _write_csv(output_dir / "metrics_client_final.csv", final_rows)

    if config.logging.save_best_metrics:
        write_json(
            output_dir / "summary.json",
            {
                "best_round": best_round,
                "best_mean_test_acc": best_mean_test_acc,
                "best_mean_global_test_acc": best_mean_test_acc,
                "topology_lambda2": topology.lambda2,
                "spectral_gap": topology.spectral_gap,
                "best_metrics": best_metrics,
            },
        )
    _status(
        (
            f"[done] best_round={best_round} "
            f"best_mean_global_test_acc={best_mean_test_acc:.4f} "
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
