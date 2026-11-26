"""Анализ из Sec. 4.3 статьи: признаки после адаптации (Fig. 7 / Fig. 10), энтропия vs ошибка/loss (Fig. 1, 2, 6)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .data import batches, to_float
from .tta import TTAMethod


@torch.no_grad()
def extract_features(model_or_method, x: torch.Tensor, batch_size: int, device, layer: str | None = None) -> torch.Tensor:
    """Признаки слоя `layer` (по имени модуля; None — вход последнего Linear, т. е. penultimate).

    Для TTA-метода forward идёт без обновлений (adapt=False), но с его нормализацией (батч-статистики
    у BN/Tent), поэтому батчи должны быть те же, что при адаптации. 4D-карты усредняются по пространству.
    """
    is_method = isinstance(model_or_method, TTAMethod)
    model = model_or_method.model if is_method else model_or_method
    modules = dict(model.named_modules())
    if layer is None:
        target = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
        grab_input = True
    else:
        target, grab_input = modules[layer], False
    feats = []

    def hook(_m, inp, out):
        f = inp[0] if grab_input else out
        feats.append((f.mean((2, 3)) if f.dim() == 4 else f).float().cpu())

    h = target.register_forward_hook(hook)
    try:
        if is_method:
            prev, model_or_method.adapt = model_or_method.adapt, False
        elif model.training:
            raise ValueError("pass a model in eval mode or a TTA method")
        for xb, _ in batches(x, torch.zeros(len(x)), batch_size):
            model_or_method(to_float(xb.to(device)))
    finally:
        h.remove()
        if is_method:
            model_or_method.adapt = prev
    return torch.cat(feats)


def pca_2d(reference: torch.Tensor, *others: torch.Tensor):
    """PCA по reference-признакам, проекция reference и остальных на 2 первые компоненты."""
    mean = reference.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(reference - mean, q=2, center=False)
    return [((f - mean) @ v[:, :2]).numpy() for f in (reference, *others)]


def feature_shift(features: dict[str, torch.Tensor], reference: torch.Tensor, oracle: torch.Tensor | None = None):
    """Средняя L2-дистанция признаков каждого метода до reference (те же картинки без corruption)
    и до oracle (те же картинки, модель адаптирована по истинным меткам)."""
    import pandas as pd
    rows = {}
    for name, f in features.items():
        row = {"dist_to_reference": (f - reference).norm(dim=1).mean().item()}
        if oracle is not None:
            row["dist_to_oracle"] = (f - oracle).norm(dim=1).mean().item()
        rows[name] = row
    return pd.DataFrame(rows).T.round(3)


def binned(x: np.ndarray, y: np.ndarray, bins: int = 10, edges: np.ndarray | None = None):
    """Среднее y в бинах по x (равные интервалы на [0, 1], как ось Fig. 1)."""
    edges = np.linspace(0, 1, bins + 1) if edges is None else edges
    idx = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    centers = (edges[:-1] + edges[1:]) / 2
    mean = np.array([y[idx == i].mean() if (idx == i).any() else np.nan for i in range(len(centers))])
    count = np.bincount(idx, minlength=len(centers))
    return centers, mean, count
