from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader


@dataclass
class ClientEvalResult:
    client_id: int
    train_loss: float
    train_acc: float
    global_test_loss: float
    global_test_acc: float
    personalized_test_loss: float
    personalized_test_acc: float

    @property
    def test_loss(self) -> float:
        return self.global_test_loss

    @property
    def test_acc(self) -> float:
        return self.global_test_acc


def evaluate_loader(model, loader: DataLoader, loss_name: str, device: torch.device) -> Dict[str, float]:
    total_loss = 0.0
    total_correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            if loss_name == "bce":
                targets = targets.float().to(device)
                logits = model(inputs).view(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
                predictions = (torch.sigmoid(logits) >= 0.5).float()
                total_correct += (predictions == targets).sum().item()
            else:
                targets = targets.long().to(device)
                logits = model(inputs)
                loss = torch.nn.functional.cross_entropy(logits, targets)
                predictions = logits.argmax(dim=1)
                total_correct += (predictions == targets).sum().item()
            total += targets.shape[0]
            total_loss += loss.item() * targets.shape[0]
    return {"loss": total_loss / max(total, 1), "acc": total_correct / max(total, 1)}


def evaluate_model(model, dataset, loss_name: str, batch_size: int, device: torch.device) -> Dict[str, float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return evaluate_loader(model, loader, loss_name, device)


def aggregate_client_results(results: List[ClientEvalResult]) -> Dict[str, float]:
    global_test_acc = np.array([item.global_test_acc for item in results], dtype=np.float64)
    personalized_test_acc = np.array([item.personalized_test_acc for item in results], dtype=np.float64)
    train_acc = np.array([item.train_acc for item in results], dtype=np.float64)
    global_test_loss = np.array([item.global_test_loss for item in results], dtype=np.float64)
    personalized_test_loss = np.array([item.personalized_test_loss for item in results], dtype=np.float64)
    train_loss = np.array([item.train_loss for item in results], dtype=np.float64)
    return {
        "mean_global_test_acc": float(global_test_acc.mean()),
        "worst_global_test_acc": float(global_test_acc.min()),
        "global_client_acc_std": float(global_test_acc.std()),
        "mean_global_test_loss": float(global_test_loss.mean()),
        "personalized_mean_test_acc": float(personalized_test_acc.mean()),
        "personalized_worst_client_acc": float(personalized_test_acc.min()),
        "personalized_client_acc_std": float(personalized_test_acc.std()),
        "personalized_mean_test_loss": float(personalized_test_loss.mean()),
        "mean_test_acc": float(global_test_acc.mean()),
        "worst_client_acc": float(global_test_acc.min()),
        "client_acc_std": float(global_test_acc.std()),
        "mean_train_acc": float(train_acc.mean()),
        "mean_test_loss": float(global_test_loss.mean()),
        "mean_train_loss": float(train_loss.mean()),
    }
