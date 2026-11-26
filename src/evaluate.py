"""Оценка методов на потоке тестовых батчей и свипы по сдвигам.

Протокол (статья Sec. 4 + официальный cifar10c.py):
  * для каждого (severity, corruption) метод сбрасывается к source-весам;
  * порядок тестовых примеров перемешан и ОДИНАКОВ для всех методов
    («We control for ordering by shuffling and sharing the order across methods»);
  * online-ошибка — по предсказаниям в момент прихода батча (до шага адаптации на нём);
  * offline-ошибка — «the model is first updated and then inference is repeated»: после `epochs` эпох
    обновлений делается ещё один проход без обновлений. Table 2 (CIFAR-C) и Table 3 (digits) — offline,
    1 эпоха (Table 3 ещё и 10 эпох); ImageNet-C 44.0% — online, 42.3% — offline.

Результат прогона (dict, хранится в ResultStore):
  online_error   — ошибка первого прохода (с обновлениями)
  epoch_errors   — онлайн-ошибка каждой эпохи обновлений
  offline_error  — ошибка повторного инференса после всех эпох (если offline=True)
  per_batch      — динамика первого прохода (ошибка/энтропия/уверенность/loss по батчам)
"""
from __future__ import annotations

import time
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint import ResultStore
from .data import CORRUPTION_SHORT, batches, to_float
from .tta import TTAMethod, build_method, softmax_entropy


@torch.no_grad()
def run_stream(method: TTAMethod, stream: Iterable, device, adapt: bool = True, per_example: bool = False) -> dict:
    """Один проход потока (x, y)-батчей через метод.

    adapt=False — инференс без обновлений. per_example=True — дополнительно вернуть энтропию, CE-loss и
    корректность каждого примера (для анализа, Fig. 1/2/6).
    """
    prev_adapt, method.adapt = method.adapt, adapt
    wrong, total = 0, 0
    per_batch = {"error": [], "entropy": [], "confidence": [], "loss": []}
    ex = {"entropy": [], "loss": [], "correct": []}
    try:
        for xb, yb in stream:
            xb = to_float(xb.to(device, non_blocking=True))
            yb = yb.to(device, non_blocking=True)
            if method.needs_labels:
                method.labels = yb
            out = method(xb).float()
            pred = out.argmax(1)
            w = (pred != yb).sum().item()
            wrong += w
            total += len(yb)
            ent = softmax_entropy(out)
            per_batch["error"].append(w / len(yb))
            per_batch["entropy"].append(ent.mean().item())
            per_batch["confidence"].append(out.softmax(1).max(1).values.mean().item())
            per_batch["loss"].append(method.last_loss if adapt else None)
            if per_example:
                ex["entropy"].append(ent.cpu())
                ex["loss"].append(F.cross_entropy(out, yb, reduction="none").cpu())
                ex["correct"].append((pred == yb).cpu())
    finally:
        method.adapt = prev_adapt
    res = {"error": wrong / max(total, 1), "n": total, "per_batch": per_batch}
    if per_example:
        res["per_example"] = {k: torch.cat(v).numpy() for k, v in ex.items()}
    return res


def _stream(data, batch_size: int, perm: torch.Tensor | None = None):
    if isinstance(data, tuple):
        x, y = data
        if perm is not None:
            x, y = x[perm], y[perm]
        return batches(x, y, batch_size)
    return data  # DataLoader (ImageNet-C): порядок фиксирован внутри загрузчика


def adapt_and_evaluate(method: TTAMethod, data, batch_size: int, device, epochs: int = 1, offline: bool = True,
                       seed: int = 0, per_example: bool = False) -> dict:
    """Полный протокол на одном наборе: `epochs` эпох обновлений (+ финальный инференс без обновлений).

    Первая эпоха идёт в исходном (уже перемешанном загрузчиком) порядке — это и есть online-поток;
    следующие эпохи — в новом случайном порядке (фиксированный seed).
    """
    g = torch.Generator().manual_seed(seed)
    epoch_errors, first = [], None
    for ep in range(epochs):
        perm = None if ep == 0 or not isinstance(data, tuple) else torch.randperm(len(data[0]), generator=g)
        r = run_stream(method, _stream(data, batch_size, perm), device, adapt=True,
                       per_example=per_example and not offline and ep == epochs - 1)
        epoch_errors.append(r["error"])
        if ep == 0:
            first = r
        last = r
    res = {"online_error": epoch_errors[0], "epoch_errors": epoch_errors, "n": first["n"],
           "per_batch": first["per_batch"]}
    if offline:
        r = run_stream(method, _stream(data, batch_size), device, adapt=False, per_example=per_example)
        res["offline_error"] = r["error"]
        last = r
    if per_example:
        res["per_example"] = last["per_example"]
    return res


def sweep(source_model, methods: dict[str, dict], loader: Callable[[str, int], object], corruptions, severities,
          store: ResultStore, tag: str, device, batch_size: int = 128, epochs: int = 1, offline: bool = True,
          reset_each: bool = True, keep_per_batch: bool = True, recompute: bool = False, log=print) -> None:
    """Запускает каждый метод на каждом (severity, corruption) и кладёт результат в `store`.

    methods:  {"tent": {"lr": 1e-3, ...}, "norm": {}, ...} — имя -> kwargs для build_method.
              Ключ может быть произвольным (например "tent_lr1e-4"), тогда метод берётся из kw["method"].
    loader:   (corruption, severity) -> (x, y) тензоры ИЛИ итерируемый DataLoader (ImageNet-C).
    Ключи результата: f"{tag}/{method_key}/s{severity}/{corruption}". Готовые ключи пропускаются,
    поэтому после падения Colab свип продолжается с места остановки.
    reset_each=False — continual-режим: один и тот же метод идёт через все сдвиги подряд без сброса.
    """
    for key, kw in methods.items():
        kw = dict(kw)
        name = kw.pop("method", key)
        method = None
        keys = [f"{tag}/{key}/s{s}/{c}" for s in severities for c in corruptions]
        if not recompute and not reset_each and all(k in store for k in keys):
            continue  # continual-поток нельзя продолжить с середины: считаем либо целиком, либо никак
        for sev in severities:
            for cor in corruptions:
                rkey = f"{tag}/{key}/s{sev}/{cor}"
                if rkey in store and not recompute and reset_each:
                    continue
                if method is None or reset_each:
                    method = build_method(name, source_model, **kw).to(device)
                t0 = time.time()
                res = adapt_and_evaluate(method, loader(cor, sev), batch_size, device, epochs=epochs, offline=offline)
                res["time_s"] = time.time() - t0
                if not keep_per_batch:
                    res.pop("per_batch")
                store.set(rkey, res)
                msg = f"online {100 * res['online_error']:6.2f}%"
                if "offline_error" in res:
                    msg += f"  offline {100 * res['offline_error']:6.2f}%"
                log(f"{tag:>14} | {key:<22} s{sev} {cor:<18} {msg}  ({res['time_s']:.1f}s)")


def _metric(r: dict | None, metric: str) -> float:
    if r is None:
        return np.nan
    if metric == "last_epoch":
        return 100 * r["epoch_errors"][-1]
    return 100 * r.get(metric, r.get("online_error", np.nan))


def table(store: ResultStore, tag: str, severity: int = 5, methods: list[str] | None = None,
          corruptions=None, metric: str = "offline_error", short: bool = True):
    """Таблица ошибок (%) метод × corruption + столбец mean.

    metric: "offline_error" (протокол Table 2/3) | "online_error" | "last_epoch".
    """
    import pandas as pd
    from .data import CORRUPTIONS
    corruptions = list(corruptions or CORRUPTIONS)
    if methods is None:
        methods = sorted({k.split("/")[1] for k in store.keys(f"{tag}/")})
    rows = {}
    for m in methods:
        rows[m] = {(CORRUPTION_SHORT.get(c, c) if short else c): _metric(store.get(f"{tag}/{m}/s{severity}/{c}"), metric)
                   for c in corruptions}
    df = pd.DataFrame(rows).T
    df["mean"] = df.mean(axis=1, skipna=False)
    return df.round(2)


def severity_table(store: ResultStore, tag: str, methods: list[str], severities=(1, 2, 3, 4, 5), corruptions=None,
                   metric: str = "offline_error"):
    """Средняя по corruption'ам ошибка (%) для каждой severity: DataFrame метод × severity (+ среднее)."""
    import pandas as pd
    out = {m: {s: table(store, tag, s, [m], corruptions, metric)["mean"].iloc[0] for s in severities} for m in methods}
    df = pd.DataFrame(out).T
    df["mean"] = df.mean(axis=1)
    return df.round(2)
