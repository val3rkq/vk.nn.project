"""Датасеты.

Все «маленькие» датасеты (CIFAR, CIFAR-C, цифры) грузятся целиком в uint8-тензоры NCHW:
так батчи режутся прямо на GPU, без DataLoader и без упора в 2 CPU-ядра Colab.
Перевод в float [0, 1] — через `to_float`; нормализация (mean/std) живёт внутри модели,
поэтому BN-слои и Tent видят ровно то же, что и при обучении.

Всё скачиваемое живёт на Drive (`paths.data`) и качается один раз: архивы CIFAR-C (~2.9 ГБ каждый,
с докачкой после обрыва) и файлы torchvision (CIFAR-10/100, SVHN, MNIST, USPS — передавайте
`root=paths.data / "torchvision"`). В каждой сессии CIFAR-C только распаковывается на локальный диск.
"""
from __future__ import annotations

import os
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# 15 corruption'ов из Hendrycks & Dietterich (2019), порядок как в статье Tent / RobustBench
CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
)
CORRUPTION_SHORT = dict(zip(CORRUPTIONS, (
    "gauss", "shot", "impul", "defcs", "gls", "mtn", "zm", "snw", "frst", "fg", "brt",
    "cnt", "els", "pxl", "jpg",
)))

CIFAR_C = {
    "cifar10": ("CIFAR-10-C", "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"),
    "cifar100": ("CIFAR-100-C", "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1"),
}
NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "svhn": 10, "mnist": 10, "usps": 10, "mnistm": 10, "imagenet": 1000}

MEAN_STD = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "digits": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


# ---------------------------------------------------------------------------- utils
def to_float(x: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] -> float [0, 1]; float-тензоры не трогаем."""
    return x.float().div_(255.0) if x.dtype == torch.uint8 else x.float()


def download(url: str, dst: str | Path, chunk: int = 1 << 20) -> Path:
    """Скачивание с прогресс-баром в ноутбуке и докачкой: недокачанный `<dst>.part` продолжается
    с места обрыва (HTTP Range), если сервер это поддерживает — поэтому архивы качаем сразу на Drive."""
    from tqdm.auto import tqdm
    dst = Path(dst)
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    # User-Agent не подменяем: Zenodo отвечает 403 на «браузерный» UA, а стандартный пропускает (и умеет Range)
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        if done and r.status != 206:  # сервер не умеет докачку — начинаем заново
            done = 0
        size = int(r.headers.get("Content-Length") or 0)
        print(f"downloading {url}\n  -> {dst}" + (f" (resume from {done / 2**20:.0f} MB)" if done else ""))
        with open(part, "ab" if done else "wb") as f, \
                tqdm(total=size + done or None, initial=done, unit="B", unit_scale=True, unit_divisor=1024,
                     desc=dst.name, mininterval=1) as bar:
            while block := r.read(chunk):
                f.write(block)
                bar.update(len(block))
    os.replace(part, dst)
    return dst


def _extract(archive: Path, target_dir: Path) -> None:
    print(f"extracting {archive.name} -> {target_dir} (1–3 мин)")
    with tarfile.open(archive) as tf:
        try:
            tf.extractall(target_dir, filter="data")
        except TypeError:  # python < 3.12
            tf.extractall(target_dir)


def random_crop_flip(x: torch.Tensor, pad: int = 4, flip: bool = True) -> torch.Tensor:
    """RandomCrop(32, padding=4) + RandomHorizontalFlip, батчево и на том же устройстве."""
    n, c, h, w = x.shape
    dev = x.device
    xp = F.pad(x, (pad, pad, pad, pad))
    i = torch.randint(0, 2 * pad + 1, (n,), device=dev)
    j = torch.randint(0, 2 * pad + 1, (n,), device=dev)
    rows = (i[:, None] + torch.arange(h, device=dev)[None])[:, None, :, None]
    cols = (j[:, None] + torch.arange(w, device=dev)[None])[:, None, None, :]
    out = xp[torch.arange(n, device=dev)[:, None, None, None], torch.arange(c, device=dev)[None, :, None, None], rows, cols]
    if flip:
        mask = torch.rand(n, device=dev) < 0.5
        out = torch.where(mask[:, None, None, None], out.flip(3), out)
    return out


def batches(x: torch.Tensor, y: torch.Tensor, batch_size: int):
    """Итератор по батчам тензорного датасета в фиксированном порядке (тестовый поток)."""
    for i in range(0, len(x), batch_size):
        yield x[i:i + batch_size], y[i:i + batch_size]


# ---------------------------------------------------------------------------- CIFAR
def load_cifar(name: str, train: bool, root: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    from torchvision import datasets
    cls = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}[name]
    ds = cls(str(root), train=train, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,32,32
    y = torch.tensor(ds.targets, dtype=torch.long)
    return x, y


def prepare_cifar_c(name: str, paths) -> Path:
    """Гарантирует, что CIFAR-10-C / CIFAR-100-C распакован на локальном диске. Возвращает папку.

    Архив (~2.9 ГБ) качается прямо на Drive (`paths.data`): один раз за всё время, с докачкой после обрыва
    сессии. В каждой новой сессии он только распаковывается с Drive на быстрый локальный диск (1–3 мин).
    """
    folder, url = CIFAR_C[name]
    target = Path(paths.local_data) / folder
    if (target / "labels.npy").exists():
        return target
    archive = download(url, Path(paths.data) / f"{folder}.tar")
    _extract(archive, Path(paths.local_data))
    return target


def stream_order(n: int, seed: int | None = 0) -> torch.Tensor:
    """Фиксированный порядок тестового потока. Статья: «We control for ordering by shuffling and sharing
    the order across methods». seed=None — исходный порядок (как в официальном cifar10c.py)."""
    if seed is None:
        return torch.arange(n)
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed))


def load_cifar_c(folder: str | Path, corruption: str, severity: int, n_examples: int = 10000,
                 shuffle_seed: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Первые `n_examples` из 10000 картинок CIFAR-C (corruption, severity) в порядке `stream_order`.

    i-я картинка CIFAR-C — это i-я картинка тестового CIFAR, поэтому `stream_order(n, seed)` даёт индексы
    соответствующих чистых картинок (нужно для анализа признаков, Fig. 7).
    """
    assert 1 <= severity <= 5 and n_examples <= 10000
    folder = Path(folder)
    lo = (severity - 1) * 10000
    x = np.load(folder / f"{corruption}.npy", mmap_mode="r")[lo:lo + n_examples]
    y = np.load(folder / "labels.npy")[lo:lo + n_examples]
    x = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(y.astype(np.int64))
    order = stream_order(len(x), shuffle_seed)
    return x[order], y[order]


# ---------------------------------------------------------------------------- digits
def _resize_gray(x: torch.Tensor, size: int = 32) -> torch.Tensor:
    """N,H,W (uint8, grayscale) -> N,3,size,size uint8."""
    x = x.float()[:, None]
    if x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x.round().clamp_(0, 255).to(torch.uint8).repeat(1, 3, 1, 1)


def load_digits(name: str, train: bool, root: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """SVHN (source) и MNIST / USPS / MNIST-M (target) в виде 3x32x32 uint8."""
    from torchvision import datasets
    root = str(root)
    if name == "svhn":
        ds = datasets.SVHN(root, split="train" if train else "test", download=True)
        return torch.from_numpy(ds.data).contiguous(), torch.from_numpy(ds.labels.astype(np.int64))
    if name == "mnist":
        ds = datasets.MNIST(root, train=train, download=True)
        return _resize_gray(ds.data), ds.targets.long()
    if name == "usps":
        ds = datasets.USPS(root, train=train, download=True)
        return _resize_gray(torch.from_numpy(np.asarray(ds.data))), torch.tensor(ds.targets, dtype=torch.long)
    if name == "mnistm":
        # В torchvision MNIST-M нет; берём готовую копию с HuggingFace Hub (нужен `pip install datasets`).
        from datasets import load_dataset
        ds = load_dataset("Mike0307/MNIST-M", split="train" if train else "test", cache_dir=os.path.join(root, "hf"))
        imgs = np.stack([np.asarray(im.convert("RGB").resize((32, 32))) for im in ds["image"]])
        return torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous(), torch.tensor(ds["label"], dtype=torch.long)
    raise ValueError(name)


# ---------------------------------------------------------------------------- ImageNet-C
def imagenet_c_loader(root: str | Path, corruption: str, severity: int, batch_size: int = 64,
                      n_examples: int | None = 5000, seed: int = 0, num_workers: int = 2):
    """ImageNet-C лежит как <root>/<corruption>/<severity>/<wnid>/*.JPEG (картинки уже 224x224).

    Датасет огромный (десятки ГБ), поэтому по умолчанию берём фиксированное случайное подмножество
    `n_examples` картинок. Порядок перемешан один раз и фиксирован (поток для онлайн-адаптации).
    """
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms
    ds = datasets.ImageFolder(str(Path(root) / corruption / str(severity)),
                              transform=transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor()]))
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)
    if n_examples is not None:
        idx = idx[:n_examples]
    return DataLoader(Subset(ds, idx.tolist()), batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)
