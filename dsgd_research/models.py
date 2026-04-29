from __future__ import annotations

import torch
from torch import nn
from torchvision.models import resnet18


class SyntheticTwoPatchCNN(nn.Module):
    def __init__(self, dimension: int, width: int) -> None:
        super().__init__()
        self.dimension = dimension
        self.width = width
        self.pos = nn.Parameter(torch.randn(width, dimension) * 0.01)
        self.neg = nn.Parameter(torch.randn(width, dimension) * 0.01)

    def _forward_group(self, weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        patch1 = torch.relu(x[:, 0, :] @ weights.t())
        patch2 = torch.relu(x[:, 1, :] @ weights.t())
        return (patch1 + patch2).mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_group(self.pos, x) - self._forward_group(self.neg, x)


class Conv4(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 3, hidden_channels: int = 64) -> None:
        super().__init__()
        channels = [hidden_channels, hidden_channels * 2, hidden_channels * 2, hidden_channels * 4]
        layers = []
        current = in_channels
        for out in channels:
            layers.extend(
                [
                    nn.Conv2d(current, out, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            current = out
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(channels[-1] * 2 * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x.flatten(start_dim=1))


def build_model(name: str, num_classes: int, **kwargs) -> nn.Module:
    name = name.lower()
    if name == "resnet18":
        model = resnet18(num_classes=num_classes)
        return model
    if name == "conv4":
        return Conv4(
            num_classes=num_classes,
            in_channels=kwargs.get("in_channels", 3),
            hidden_channels=kwargs.get("hidden_channels", 64),
        )
    if name == "synthetic_cnn":
        return SyntheticTwoPatchCNN(dimension=kwargs["dimension"], width=kwargs.get("width", 2048))
    raise ValueError(f"Unsupported model: {name}")
