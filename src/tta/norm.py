"""BN — test-time normalization (Nado et al., 2020; Schneider et al., 2020).

Бейзлайн из статьи: параметры не обучаются, но BN-слои нормализуют по статистикам тестового батча.
Tent = BN + обучение аффинных параметров BN по энтропии, поэтому разница BN -> Tent
показывает вклад именно минимизации энтропии.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .base import TTAMethod, use_batch_stats


class Norm(TTAMethod):
    name = "norm"

    def __init__(self, model: nn.Module):
        model.eval()
        model.requires_grad_(False)
        use_batch_stats(model)
        super().__init__(model)

    @torch.no_grad()
    def forward_and_adapt(self, x):
        return self.model(x)
