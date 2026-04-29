from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    return torch.cat([param.detach().flatten().cpu() for param in model.parameters()])


def mean_state_norm(models: Iterable[torch.nn.Module]) -> float:
    vectors = [flatten_state_dict(model) for model in models]
    stacked = torch.stack(vectors, dim=0)
    return stacked.mean(dim=0).norm(p=2).item()


def consensus_gap(models: Iterable[torch.nn.Module]) -> float:
    vectors = [flatten_state_dict(model) for model in models]
    stacked = torch.stack(vectors, dim=0)
    mean_vec = stacked.mean(dim=0, keepdim=True)
    return (stacked - mean_vec).norm(p=2, dim=1).mean().item()


def clone_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
