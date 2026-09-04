from __future__ import annotations

import torch
from torch import nn
from torchvision.models import resnet18


class SyntheticTwoPatchCNN(nn.Module):
    def __init__(self, dimension: int, width: int, init_std: float = 0.01) -> None:
        super().__init__()
        self.dimension = dimension
        self.width = width
        self.init_std = init_std
        self.pos = nn.Parameter(torch.randn(width, dimension) * init_std)
        self.neg = nn.Parameter(torch.randn(width, dimension) * init_std)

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


class HuangCifarCNN(nn.Module):
    """Two-convolution/three-linear CIFAR network used by Huang et al."""

    def __init__(self, num_classes: int, in_channels: int = 3, use_batch_norm: bool = False) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=5)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5)
        self.fc1 = nn.Linear(32 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
        self.bn1 = nn.BatchNorm2d(16) if use_batch_norm else nn.Identity()
        self.bn2 = nn.BatchNorm2d(32) if use_batch_norm else nn.Identity()
        self.bn3 = nn.BatchNorm1d(120) if use_batch_norm else nn.Identity()
        self.bn4 = nn.BatchNorm1d(84) if use_batch_norm else nn.Identity()

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.max_pool2d(torch.relu(self.bn1(self.conv1(x))), 2)
        x = torch.nn.functional.max_pool2d(torch.relu(self.bn2(self.conv2(x))), 2)
        x = torch.relu(self.bn3(self.fc1(x.flatten(start_dim=1))))
        return torch.relu(self.bn4(self.fc2(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.forward_features(x))


class HuangDigitsCNN(nn.Module):
    """Digits-5 CNN used by Huang et al., with optional BatchNorm ablation."""

    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 3,
        use_batch_norm: bool = True,
        kaiming_init: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=5, stride=1, padding=2)
        self.bn1 = nn.BatchNorm2d(64) if use_batch_norm else nn.Identity()
        self.conv2 = nn.Conv2d(64, 64, kernel_size=5, stride=1, padding=2)
        self.bn2 = nn.BatchNorm2d(64) if use_batch_norm else nn.Identity()
        self.conv3 = nn.Conv2d(64, 128, kernel_size=5, stride=1, padding=2)
        self.bn3 = nn.BatchNorm2d(128) if use_batch_norm else nn.Identity()
        self.fc1 = nn.Linear(128 * 7 * 7, 2048)
        self.bn4 = nn.BatchNorm1d(2048) if use_batch_norm else nn.Identity()
        self.fc2 = nn.Linear(2048, 512)
        self.bn5 = nn.BatchNorm1d(512) if use_batch_norm else nn.Identity()
        self.fc3 = nn.Linear(512, num_classes)
        if kaiming_init:
            self._reset_relu_parameters()

    def _reset_relu_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.max_pool2d(torch.relu(self.bn1(self.conv1(x))), 2)
        x = torch.nn.functional.max_pool2d(torch.relu(self.bn2(self.conv2(x))), 2)
        x = torch.relu(self.bn3(self.conv3(x)))
        x = torch.relu(self.bn4(self.fc1(x.flatten(start_dim=1))))
        return torch.relu(self.bn5(self.fc2(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.forward_features(x))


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
    if name in {"huang_cnn", "huang_cnn_bn"}:
        return HuangCifarCNN(
            num_classes=num_classes,
            in_channels=kwargs.get("in_channels", 3),
            use_batch_norm=name.endswith("_bn"),
        )
    if name in {
        "huang_digits_cnn",
        "huang_digits_cnn_no_bn",
        "huang_digits_cnn_no_bn_kaiming",
    }:
        return HuangDigitsCNN(
            num_classes=num_classes,
            in_channels=kwargs.get("in_channels", 3),
            use_batch_norm=name == "huang_digits_cnn",
            kaiming_init=name == "huang_digits_cnn_no_bn_kaiming",
        )
    if name == "synthetic_cnn":
        return SyntheticTwoPatchCNN(
            dimension=kwargs["dimension"],
            width=kwargs.get("width", 2048),
            init_std=kwargs.get("init_std", 0.01),
        )
    raise ValueError(f"Unsupported model: {name}")
