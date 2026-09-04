from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_project_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return project_root() / path


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def flatten_state_dict(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([param.detach().flatten() for param in model.parameters()])


def _parameter_groups(models: Iterable[torch.nn.Module]):
    model_list = list(models)
    return model_list, zip(*(model.parameters() for model in model_list))


def _to_cpu_float(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(device="cpu", dtype=torch.float32).clone()


def mean_state_norm(models: Iterable[torch.nn.Module]) -> float:
    model_list, parameter_groups = _parameter_groups(models)
    if not model_list:
        return 0.0

    total_sq_norm = 0.0
    inv_count = 1.0 / len(model_list)
    with torch.no_grad():
        for params in parameter_groups:
            mean_param = torch.zeros_like(params[0], device="cpu", dtype=torch.float32)
            for param in params:
                mean_param.add_(_to_cpu_float(param), alpha=inv_count)
            total_sq_norm += mean_param.pow(2).sum().item()
    return math.sqrt(total_sq_norm)


def consensus_gap(models: Iterable[torch.nn.Module]) -> float:
    model_list, parameter_groups = _parameter_groups(models)
    if len(model_list) <= 1:
        return 0.0

    inv_count = 1.0 / len(model_list)
    client_sq_distances = [0.0 for _ in model_list]
    with torch.no_grad():
        for params in parameter_groups:
            mean_param = torch.zeros_like(params[0], device="cpu", dtype=torch.float32)
            for param in params:
                mean_param.add_(_to_cpu_float(param), alpha=inv_count)

            for idx, param in enumerate(params):
                diff = _to_cpu_float(param)
                diff.sub_(mean_param)
                client_sq_distances[idx] += diff.pow(2).sum().item()

    return sum(math.sqrt(value) for value in client_sq_distances) / len(client_sq_distances)


def clone_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
