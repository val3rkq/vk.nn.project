"""Методы test-time адаптации и фабрика `build_method`.

    method = build_method("tent", source_model, lr=1e-3)   # копия модели, source не портится
    logits = method(x_batch)                               # предсказание + шаг адаптации
    method.adapt = False; logits = method(x_batch)         # инференс без обновлений (offline-протокол)
    method.reset()                                         # вернуться к source-весам
"""
from __future__ import annotations

from copy import deepcopy

import torch.nn as nn

from .base import Source, TTAMethod, setup_optimizer, softmax_entropy, use_batch_stats
from .norm import Norm
from .pl import Oracle, PseudoLabel
from .tent import Tent, collect_params, configure_model

METHODS = ("source", "norm", "pl", "tent", "oracle")

# Sec. 4 «Optimization»: ImageNet — SGD с momentum, BS=64, LR=0.00025; остальные датасеты — Adam, BS=128, LR=0.001.
# nesterov=True и beta=0.9 — значения по умолчанию из официального conf.py.
PAPER_OPTIM = {
    "cifar": dict(optimizer="adam", lr=1e-3, beta=0.9, weight_decay=0.0),
    "digits": dict(optimizer="adam", lr=1e-3, beta=0.9, weight_decay=0.0),
    "imagenet": dict(optimizer="sgd", lr=2.5e-4, momentum=0.9, nesterov=True, weight_decay=0.0),
}
PAPER_BATCH_SIZE = {"cifar": 128, "digits": 128, "imagenet": 64}


def build_method(name: str, source_model: nn.Module, *, optimizer: str = "adam", lr: float = 1e-3,
                 momentum: float = 0.9, beta: float = 0.9, weight_decay: float = 0.0, nesterov: bool = True,
                 steps: int = 1, episodic: bool = False, update: str = "bn_affine", stats: str = "test",
                 threshold: float = 0.9) -> TTAMethod:
    model = deepcopy(source_model)
    if name == "source":
        return Source(model)
    if name in ("norm", "bn"):
        return Norm(model)
    if name in ("tent", "pl", "oracle"):
        model = configure_model(model, update=update, stats=stats)
        params, _ = collect_params(model)
        opt = setup_optimizer(params, optimizer, lr=lr, momentum=momentum, beta=beta,
                              weight_decay=weight_decay, nesterov=nesterov)
        if name == "tent":
            return Tent(model, opt, steps=steps, episodic=episodic)
        if name == "pl":
            return PseudoLabel(model, opt, threshold=threshold, steps=steps, episodic=episodic)
        return Oracle(model, opt, steps=steps, episodic=episodic)
    raise ValueError(f"unknown method {name!r}; expected one of {METHODS}")


__all__ = [
    "METHODS", "PAPER_BATCH_SIZE", "PAPER_OPTIM", "Norm", "Oracle", "PseudoLabel", "Source", "TTAMethod", "Tent",
    "build_method", "collect_params", "configure_model", "setup_optimizer", "softmax_entropy", "use_batch_stats",
]
