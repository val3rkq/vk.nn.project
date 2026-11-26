"""Окружение: Google Colab + Google Drive или локальный запуск.

Схема хранения:
    <Drive>/MyDrive/vk.nn.project/          (persistent, переживает перезапуск Colab)
        data/                 архивы датасетов (CIFAR-10-C.tar, ...) — качаются один раз
        checkpoints/          чекпоинты source-моделей (last.pt / best.pt / final.pt)
        results/<member>/     json с результатами экспериментов (кэш: готовое не пересчитывается)
        figures/<member>/     графики
    /content/data/            распакованные данные на быстром локальном диске Colab

Локально (без Colab) всё то же самое лежит в <repo>/artifacts/ (или в $VKNN_ROOT).
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRIVE_DIR = "vk.nn.project"


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass
class Paths:
    member: str
    root: Path          # корень персистентного хранилища (Drive)
    data: Path          # архивы датасетов (персистентно)
    local_data: Path    # распакованные датасеты (быстрый диск)
    checkpoints: Path   # чекпоинты моделей (общие для всех ноутбуков участника)
    results: Path       # результаты экспериментов участника
    figures: Path       # картинки участника

    def __str__(self) -> str:
        return "\n".join(f"{f.name:>12}: {getattr(self, f.name)}" for f in fields(self))


def setup_paths(member: str, drive_dir: str = DEFAULT_DRIVE_DIR, local_data: str | None = None) -> Paths:
    """Монтирует Drive (в Colab) и создаёт структуру папок."""
    if in_colab():
        from google.colab import drive
        if not os.path.isdir("/content/drive/MyDrive"):
            drive.mount("/content/drive")
        root = Path("/content/drive/MyDrive") / drive_dir
        local = Path(local_data or "/content/data")
    else:
        root = Path(os.environ.get("VKNN_ROOT", REPO_ROOT / "artifacts"))
        local = Path(local_data or root / "data_local")

    paths = Paths(
        member=member,
        root=root,
        data=root / "data",
        local_data=local,
        checkpoints=root / "checkpoints",
        results=root / "results" / member,
        figures=root / "figures" / member,
    )
    for f in fields(paths):
        value = getattr(paths, f.name)
        if isinstance(value, Path):
            value.mkdir(parents=True, exist_ok=True)
    return paths


def gpu_info() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return out or "no GPU"
    except (OSError, subprocess.CalledProcessError):
        return "no GPU"


def ensure_on_path() -> None:
    """Чтобы `import src` работал из ноутбуков в подпапках."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
