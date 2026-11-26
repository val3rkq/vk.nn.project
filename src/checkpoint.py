"""Чекпоинты и кэш результатов.

* CheckpointManager — состояние обучения (модель, оптимизатор, scheduler, scaler, RNG, история)
  сохраняется атомарно каждые `every` эпох; при повторном запуске обучение продолжается
  с последней эпохи. Итоговые веса — в final.pt.
* ResultStore — json-файл «ключ -> результат». Каждый прогон (метод × corruption × severity × ...)
  записывается сразу после завершения, поэтому упавшая сессия Colab теряет максимум один прогон.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Callable

import torch


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)  # атомарно: на Drive не останется полузаписанного файла


def rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except RuntimeError:  # другое число GPU — не критично
            pass


class CheckpointManager:
    def __init__(self, directory: str | Path, every: int = 1):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.every = every

    @property
    def last_path(self) -> Path:
        return self.dir / "last.pt"

    @property
    def best_path(self) -> Path:
        return self.dir / "best.pt"

    @property
    def final_path(self) -> Path:
        return self.dir / "final.pt"

    # --- обучение -----------------------------------------------------------
    def save(self, state: dict, epoch: int, metric: float | None = None, force: bool = False) -> None:
        state = dict(state, epoch=epoch, rng=rng_state())
        prev_best = state.get("best_metric")
        if metric is not None and (prev_best is None or metric > prev_best):
            state["best_metric"] = metric
            atomic_torch_save({"model": state["model"], "epoch": epoch, "metric": metric}, self.best_path)
        if force or (epoch + 1) % self.every == 0:
            atomic_torch_save(state, self.last_path)

    def load_last(self, map_location: str = "cpu") -> dict | None:
        if not self.last_path.exists():
            return None
        return torch.load(self.last_path, map_location=map_location, weights_only=False)

    # --- итоговая модель ----------------------------------------------------
    def has_final(self) -> bool:
        return self.final_path.exists()

    def save_final(self, model_state: dict, meta: dict | None = None) -> None:
        atomic_torch_save({"model": model_state, "meta": meta or {}}, self.final_path)

    def load_final(self, map_location: str = "cpu") -> dict:
        return torch.load(self.final_path, map_location=map_location, weights_only=False)


class ResultStore:
    """Простой персистентный словарь результатов (json на Drive)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, Any] = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                self._data = json.load(f)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        self._flush()

    def keys(self, prefix: str = "") -> list[str]:
        return [k for k in self._data if k.startswith(prefix)]

    def delete(self, prefix: str) -> int:
        """Удалить результаты по префиксу (например, чтобы пересчитать эксперимент)."""
        keys = self.keys(prefix)
        for k in keys:
            del self._data[k]
        if keys:
            self._flush()
        return len(keys)

    def _flush(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f)
        os.replace(tmp, self.path)

    def cached(self, key: str, fn: Callable[[], Any], recompute: bool = False) -> Any:
        if not recompute and key in self._data:
            return self._data[key]
        value = fn()
        self.set(key, value)
        return value
