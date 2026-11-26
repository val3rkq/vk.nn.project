"""Модели.

* ResNet-26 для CIFAR / цифр — та же архитектура, что в TTT (Sun et al., 2020), откуда её берёт Tent:
  pre-activation BasicBlock, 3 стадии по 4 блока, shortcut = AvgPool + zero-padding каналов.
  Ширина `width` масштабирует каналы (16/32/64)*width.
* WRN-28-10 "Standard" из RobustBench — модель, которую использует официальный код Tent для CIFAR-10-C.
* ResNet-50 (torchvision, ImageNet) — для ImageNet-C.

Нормализация входа (mean/std) встроена в модель первым слоем: на вход всегда подаётся [0, 1].
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


# ---------------------------------------------------------------------------- ResNet-26 (TTT)
def conv3x3(cin: int, cout: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False)


class Downsample(nn.Module):
    """Shortcut без параметров: усреднение по пространству + дополнение каналов нулями."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        assert cout % cin == 0
        self.avg = nn.AvgPool2d(stride)
        self.expand = cout // cin

    def forward(self, x):
        x = self.avg(x)
        return torch.cat([x] + [x.mul(0)] * (self.expand - 1), dim=1)


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, norm: Callable[[int], nn.Module], stride: int = 1,
                 downsample: nn.Module | None = None):
        super().__init__()
        self.bn1 = norm(cin)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = conv3x3(cin, cout, stride)
        self.bn2 = norm(cout)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(cout, cout)
        self.downsample = downsample

    def forward(self, x):
        r = self.conv1(self.relu1(self.bn1(x)))
        r = self.conv2(self.relu2(self.bn2(r)))
        if self.downsample is not None:
            x = self.downsample(x)
        return x + r


class ResNetCifar(nn.Module):
    def __init__(self, depth: int = 26, width: int = 1, num_classes: int = 10, in_channels: int = 3,
                 norm: Callable[[int], nn.Module] = nn.BatchNorm2d):
        super().__init__()
        assert (depth - 2) % 6 == 0, "depth = 6n + 2"
        self.n = (depth - 2) // 6
        self.inplanes = 16
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.layer1 = self._make_layer(norm, 16 * width, 1)
        self.layer2 = self._make_layer(norm, 32 * width, 2)
        self.layer3 = self._make_layer(norm, 64 * width, 2)
        self.bn = norm(64 * width)
        self.relu = nn.ReLU(inplace=True)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64 * width, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))

    def _make_layer(self, norm, planes: int, stride: int) -> nn.Sequential:
        down = Downsample(self.inplanes, planes, stride) if (stride != 1 or self.inplanes != planes) else None
        layers = [BasicBlock(self.inplanes, planes, norm, stride, down)]
        self.inplanes = planes
        layers += [BasicBlock(planes, planes, norm) for _ in range(self.n - 1)]
        return nn.Sequential(*layers)

    def features(self, x):
        x = self.conv1(x)
        x = self.layer3(self.layer2(self.layer1(x)))
        x = self.relu(self.bn(x))
        return torch.flatten(self.avgpool(x), 1)

    def forward(self, x):
        return self.fc(self.features(x))


def build_resnet26(num_classes: int, mean, std, width: int = 1, norm=nn.BatchNorm2d) -> nn.Sequential:
    return nn.Sequential(Normalize(mean, std), ResNetCifar(26, width, num_classes, norm=norm))


# ---------------------------------------------------------------------------- pretrained
def load_robustbench(name: str = "Standard", dataset: str = "cifar10", threat_model: str = "corruptions",
                     model_dir: str = "./checkpoints/robustbench") -> nn.Module:
    """Требует `pip install git+https://github.com/RobustBench/robustbench.git`.

    Модель принимает [0, 1] (нормализация внутри), как и наши модели.
    """
    from robustbench.utils import load_model
    return load_model(name, model_dir=model_dir, dataset=dataset, threat_model=threat_model)


def load_resnet50_imagenet() -> nn.Sequential:
    from torchvision.models import ResNet50_Weights, resnet50
    from .data import MEAN_STD
    mean, std = MEAN_STD["imagenet"]
    return nn.Sequential(Normalize(mean, std), resnet50(weights=ResNet50_Weights.IMAGENET1K_V1))


# ---------------------------------------------------------------------------- introspection
def count_params(model: nn.Module, only_trainable: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not only_trainable)


def bn_summary(model: nn.Module) -> dict:
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    affine = sum(m.weight.numel() + m.bias.numel() for m in bns if m.affine)
    return {"bn_layers": len(bns), "bn_affine_params": affine, "total_params": count_params(model),
            "bn_affine_share_%": round(100 * affine / max(count_params(model), 1), 3)}
