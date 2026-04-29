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
    test_loss: float
    test_acc: float


def evaluate_model(model, dataset, loss_name: str, batch_size: int, device: torch.device) -> Dict[str, float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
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


def aggregate_client_results(results: List[ClientEvalResult]) -> Dict[str, float]:
    test_acc = np.array([item.test_acc for item in results], dtype=np.float64)
    train_acc = np.array([item.train_acc for item in results], dtype=np.float64)
    test_loss = np.array([item.test_loss for item in results], dtype=np.float64)
    train_loss = np.array([item.train_loss for item in results], dtype=np.float64)
    return {
        "mean_test_acc": float(test_acc.mean()),
        "worst_client_acc": float(test_acc.min()),
        "client_acc_std": float(test_acc.std()),
        "mean_train_acc": float(train_acc.mean()),
        "mean_test_loss": float(test_loss.mean()),
        "mean_train_loss": float(train_loss.mean()),
    }
