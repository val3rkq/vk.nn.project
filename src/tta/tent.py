"""Tent: Fully Test-Time Adaptation by Entropy Minimization (Wang et al., ICLR 2021, arXiv:2006.10726).

Алгоритм (Sec. 3.3 статьи; код повторяет официальный tent.py):
  Initialization: оптимизатор собирает аффинные параметры {γ_{l,k}, β_{l,k}} всех BN-слоёв;
      остальные параметры θ заморожены; source-статистики {μ, σ} BN выбрасываются.
  Iteration: на каждом батче статистики μ, σ оцениваются по батчу во время forward,
      γ, β обновляются градиентом энтропии ∇H(ŷ) во время backward. Обновление идёт ПОСЛЕ
      предсказания текущего батча, поэтому влияет только на следующие батчи.
  Termination: online — пока идут данные; offline — сначала обновление по всем данным,
      затем повторный инференс (можно несколько эпох обновлений).

Гиперпараметры (Sec. 4): ImageNet — SGD с momentum, BS=64, LR=2.5e-4; остальные — Adam, BS=128, LR=1e-3.

Ablation-режимы (Sec. 4.3 «Tent needs feature modulation»), параметры configure_model:
  update = "bn_affine" (tent) | "classifier" (только последний слой) | "all" (все θ) | "bn_affine+classifier"
  stats  = "test" (tent: статистики по тестовому батчу) | "source" (не обновлять нормализацию)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import TTAMethod, bn_layers, softmax_entropy, use_batch_stats

UPDATE_MODES = ("bn_affine", "all", "classifier", "bn_affine+classifier")
STATS_MODES = ("test", "source")


def configure_model(model: nn.Module, update: str = "bn_affine", stats: str = "test") -> nn.Module:
    """Подготовка модели к Tent. По умолчанию — ровно как официальный configure_model."""
    assert update in UPDATE_MODES, update
    assert stats in STATS_MODES, stats
    # train mode, because tent optimizes the model to minimize entropy
    model.train()
    # disable grad, to (re-)enable only what tent updates
    model.requires_grad_(False)
    if stats == "test":
        # force use of batch stats in train and eval modes
        use_batch_stats(model)
    else:
        # ablation: оставить нормализацию по source-статистикам (BN в eval, running stats не трогаем)
        for m in bn_layers(model):
            m.eval()
    if update == "all":
        model.requires_grad_(True)
        return model
    if "bn_affine" in update:
        for m in bn_layers(model):
            m.requires_grad_(True)
    if "classifier" in update:
        last_linear = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
        last_linear.requires_grad_(True)
    return model


def collect_params(model: nn.Module) -> tuple[list[nn.Parameter], list[str]]:
    """Параметры с requires_grad=True. Для update="bn_affine" это ровно weight/bias всех BatchNorm2d,
    как в официальном collect_params."""
    params, names = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            params.append(p)
            names.append(name)
    return params, names


def check_model(model: nn.Module) -> None:
    """Как официальный check_model, но без запрета обновлять все параметры (нужно для абляции)."""
    assert model.training, "tent needs train mode: call model.train()"
    assert any(p.requires_grad for p in model.parameters()), "tent needs params to update: check which require grad"
    assert bn_layers(model), "tent needs normalization for its optimization"


class Tent(TTAMethod):
    """Tent adapts a model by entropy minimization during testing."""

    name = "tent"

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, steps: int = 1, episodic: bool = False):
        check_model(model)
        super().__init__(model, optimizer, steps, episodic)

    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x):
        # forward
        outputs = self.model(x)
        # adapt
        loss = softmax_entropy(outputs).mean(0)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.last_loss = loss.item()
        return outputs.detach()
