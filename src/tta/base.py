"""Общие куски для методов test-time адаптации."""
from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn as nn


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Энтропия предсказания H(ŷ) = -Σ_c p(ŷ_c) log p(ŷ_c) для каждого примера (Eq. 2 в статье)."""
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


def bn_layers(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]


def use_batch_stats(model: nn.Module) -> None:
    """Нормализация по статистикам текущего тестового батча (а не по running stats с train).

    Как в официальном коде: BN в train-режиме, running-статистики выключены и удалены,
    поэтому μ, σ всегда считаются по текущему батчу и никуда не накапливаются.
    """
    for m in bn_layers(model):
        m.train()
        m.track_running_stats = False
        m.running_mean = None
        m.running_var = None


def setup_optimizer(params, name: str = "adam", lr: float = 1e-3, momentum: float = 0.9,
                    beta: float = 0.9, weight_decay: float = 0.0, nesterov: bool = True) -> torch.optim.Optimizer:
    """Как `setup_optimizer` в официальном tent/cifar10c.py (там по умолчанию SGD с nesterov=True)."""
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, betas=(beta, 0.999), weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, dampening=0, weight_decay=weight_decay,
                               nesterov=nesterov)
    raise ValueError(name)


class TTAMethod(nn.Module):
    """Обёртка: forward(x) -> логиты (с адаптацией, если метод её делает); reset() -> вернуть source-веса.

    adapt=False — инференс без обновлений (BN по-прежнему нормализует по тестовому батчу). Нужен для
    offline-протокола статьи: «the model is first updated and then inference is repeated».
    needs_labels — только для oracle: перед forward в `labels` кладутся истинные метки батча.
    """

    name = "base"
    needs_labels = False

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer | None = None,
                 steps: int = 1, episodic: bool = False):
        super().__init__()
        assert steps >= 1
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.adapt = True
        self.labels: torch.Tensor | None = None
        self.last_loss: float | None = None
        self._model_state = deepcopy(model.state_dict())
        self._opt_state = deepcopy(optimizer.state_dict()) if optimizer is not None else None

    def reset(self) -> None:
        self.model.load_state_dict(self._model_state, strict=True)
        if self.optimizer is not None:
            self.optimizer.load_state_dict(self._opt_state)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.episodic:
            self.reset()
        elif not self.adapt:
            with torch.no_grad():
                return self.model(x)
        outputs = None
        for _ in range(self.steps):
            outputs = self.forward_and_adapt(x)
        return outputs

    def forward_and_adapt(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError


class Source(TTAMethod):
    """Без адаптации: исходная модель в eval-режиме (BN с running-статистиками обучения)."""

    name = "source"

    def __init__(self, model: nn.Module):
        super().__init__(model.eval())
        self.model.requires_grad_(False)

    @torch.no_grad()
    def forward_and_adapt(self, x):
        return self.model(x)
