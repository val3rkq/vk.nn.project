"""Обучение source-модели с чекпоинтами (resume после перезапуска Colab).

Рецепт по умолчанию — как у TTT для ResNet-26 на CIFAR (Tent берёт source-модели оттуда):
SGD(momentum=0.9, wd=5e-4), lr=0.1, batch 128, 150 эпох, lr/10 на эпохах 75 и 125,
аугментации RandomCrop(32, pad=4) + HorizontalFlip.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .checkpoint import CheckpointManager, set_rng_state
from .data import batches, random_crop_flip, to_float


@dataclass
class TrainConfig:
    epochs: int = 150
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    milestones: tuple[int, ...] = (75, 125)
    gamma: float = 0.1
    augment: str = "crop_flip"     # crop_flip | crop | none (для цифр — crop, флип портит цифры)
    amp: bool = True               # fp16 autocast на GPU
    seed: int = 0
    extra: dict = field(default_factory=dict)


@torch.no_grad()
def evaluate_clean(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device, batch_size: int = 500) -> float:
    """Точность в eval-режиме (BN с running-статистиками)."""
    was_training = model.training
    model.eval()
    correct = 0
    for xb, yb in batches(x, y, batch_size):
        out = model(to_float(xb.to(device, non_blocking=True)))
        correct += (out.argmax(1) == yb.to(device)).sum().item()
    model.train(was_training)
    return correct / len(x)


def train_source(model: nn.Module, x_train, y_train, x_test, y_test, cfg: TrainConfig,
                 ckpt: CheckpointManager, device, log=print) -> dict:
    """Обучает модель или продолжает с last.pt. Если есть final.pt — просто загружает веса."""
    model.to(device)
    if ckpt.has_final():
        final = ckpt.load_final()
        model.load_state_dict(final["model"])
        log(f"[train] loaded final weights from {ckpt.final_path}")
        return final["meta"]

    torch.manual_seed(cfg.seed)
    x_train, y_train = x_train.to(device), y_train.to(device)   # uint8 целиком на GPU (~150 МБ для CIFAR)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=list(cfg.milestones), gamma=cfg.gamma)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, history, best = 0, [], None
    state = ckpt.load_last()
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        set_rng_state(state["rng"])
        start_epoch, history, best = state["epoch"] + 1, state["history"], state.get("best_metric")
        log(f"[train] resumed from epoch {start_epoch} ({ckpt.last_path})")

    n = len(x_train)
    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, device=device)
        loss_sum, correct = 0.0, 0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            xb, yb = to_float(x_train[idx]), y_train[idx]
            if cfg.augment != "none":
                xb = random_crop_flip(xb, pad=4, flip=cfg.augment == "crop_flip")
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(xb)
                loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * len(idx)
            correct += (out.argmax(1) == yb).sum().item()
        sched.step()

        test_acc = evaluate_clean(model, x_test, y_test, device)
        rec = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": loss_sum / n,
               "train_acc": correct / n, "test_acc": test_acc, "time_s": time.time() - t0}
        history.append(rec)
        ckpt.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                   "scaler": scaler.state_dict(), "history": history, "best_metric": best,
                   "config": asdict(cfg)}, epoch, metric=test_acc, force=epoch == cfg.epochs - 1)
        best = test_acc if best is None else max(best, test_acc)
        log(f"[train] ep {epoch + 1:3d}/{cfg.epochs} loss {rec['train_loss']:.3f} "
            f"train {rec['train_acc']:.3f} test {test_acc:.4f} ({rec['time_s']:.0f}s)")

    meta = {"history": history, "config": asdict(cfg), "test_acc": history[-1]["test_acc"] if history else None}
    ckpt.save_final(model.state_dict(), meta)
    log(f"[train] done, final weights -> {ckpt.final_path}")
    return meta
