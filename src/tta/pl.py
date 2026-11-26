"""PL и Oracle — методы с тем же устройством, что и Tent, но другим loss.

PL (pseudo-labeling, Lee 2013) в статье: «tunes a confidence threshold, assigns predictions over the threshold
as labels, and then optimizes the model to these pseudo-labels before testing» — т. е. offline, как и Tent в
Table 2. Какие параметры обновляет PL, статья не уточняет; для честного сравнения берём те же γ, β BN,
тот же оптимизатор и нормализацию по тестовому батчу (это наш выбор).

Oracle (Fig. 7 статьи): те же γ, β, но loss — cross-entropy с ИСТИННЫМИ метками target. Это не test-time
метод, а верхняя оценка/ориентир для анализа признаков.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import TTAMethod
from .tent import check_model


class PseudoLabel(TTAMethod):
    name = "pl"

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, threshold: float = 0.9,
                 steps: int = 1, episodic: bool = False):
        check_model(model)
        super().__init__(model, optimizer, steps, episodic)
        self.threshold = threshold
        self.last_kept: float | None = None

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        outputs = self.model(x)
        with torch.no_grad():
            conf, pseudo = outputs.softmax(1).max(1)
            mask = conf >= self.threshold
        self.last_kept = mask.float().mean().item()
        if mask.any():
            loss = F.cross_entropy(outputs[mask], pseudo[mask])
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.last_loss = loss.item()
        else:
            self.last_loss = 0.0
        return outputs.detach()


class Oracle(TTAMethod):
    name = "oracle"
    needs_labels = True

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, steps: int = 1, episodic: bool = False):
        check_model(model)
        super().__init__(model, optimizer, steps, episodic)

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        assert self.labels is not None, "oracle needs labels: set method.labels before forward"
        outputs = self.model(x)
        loss = F.cross_entropy(outputs, self.labels)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.last_loss = loss.item()
        return outputs.detach()
