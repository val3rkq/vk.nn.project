"""Числа из статьи (arXiv:2006.10726v3) и README официального кода — для сравнения с нашими результатами.

Все значения — ошибка, %. Сверено с PDF статьи и README github.com/DequanWang/tent.
"""

# Table 2: CIFAR-10-C / CIFAR-100-C, severity 5, среднее по 15 corruption'ам, R-26, offline-адаптация (1 эпоха).
# RG, UDA-SS, TTT требуют source-данные/изменение обучения — у нас не воспроизводятся, даны как ориентир.
CIFAR_C = {
    #          C10-C  C100-C
    "source": (40.8, 67.2),
    "rg": (18.3, 38.9),
    "uda-ss": (16.7, 47.0),
    "ttt": (17.5, 45.0),
    "norm": (17.3, 42.6),   # в статье — «BN»
    "pl": (15.7, 41.2),
    "tent": (14.3, 37.3),
}

# Sec. 4.1 / Fig. 5: ImageNet-C, R-50, среднее по 15 типам и 5 уровням severity.
IMAGENET_C = {"source": 59.5, "norm": 49.9, "tent": 44.0, "tent_offline": 42.3,
              "ANT": 50.2, "AugMix": 51.7, "ANT+SIN": 47.4}

# Table 3: SVHN -> MNIST / MNIST-M / USPS, R-26, offline. Epochs: source+target.
DIGITS = {
    #                  MNIST  MNIST-M USPS
    "source": (18.2, 39.7, 19.3),
    "rg": (15.0, 33.4, 18.9),          # 10 + 10 эпох
    "uda-ss": (11.1, 22.2, 18.4),      # 10 + 10 эпох
    "norm": (15.7, 39.7, 18.0),        # 0 + 1
    "tent": (10.0, 37.0, 16.3),        # 0 + 1
    "tent_10ep": (8.2, 36.8, 14.4),    # 0 + 10
}
DIGIT_TARGETS = ("mnist", "mnistm", "usps")
# Sec. 4.2, SVHN -> MNIST, другие режимы Tent
DIGITS_MNIST_EXTRA = {"tent_online_1ep": 12.5, "tent_online_10ep": 8.4, "tent_offline_100ep": 6.5,
                      "tent_adapt_on_train": 6.5}   # Sec. 4.3: адаптация на MNIST train, оценка на test (vs 8.2)
# Sec. 4.2: MNIST -> SVHN — Tent проваливается
MNIST_TO_SVHN = {"source": 71.3, "tent": 79.8, "DIRT-T": 45.5, "uda-ss": 38.7}

# Sec. 4.3: адаптация на CIFAR-100-C train вместо test: 37.3 -> 34.2
CIFAR100_ADAPT_ON_TRAIN = 34.2

# Table 4: другие архитектуры, CIFAR-100-C (source / BN / tent)
OTHER_ARCHS = {"SAN-10 (pair)": (55.3, 39.7, 36.7), "SAN-10 (patch)": (48.0, 31.8, 29.2), "MDEQ (large)": (53.3, 44.9, 41.7)}

# Корреляции из анализа: Fig. 2 (энтропия vs loss по типам/уровням CIFAR-100-C) и Fig. 6 (ΔH vs ΔL).
FIG2_RANK_CORR = 0.61
FIG6_RANK_CORR = 0.22

# README официального кода: CIFAR-10-C, severity 5, RobustBench WRN-28-10 "Standard", online, batch 200.
OFFICIAL_WRN28 = {
    "source": [72.3, 65.7, 72.9, 46.9, 54.3, 34.8, 42.0, 25.1, 41.3, 26.0, 9.3, 46.7, 26.6, 58.5, 30.3],
    "norm": [28.1, 26.1, 36.3, 12.8, 35.3, 14.2, 12.1, 17.3, 17.4, 15.3, 8.4, 12.6, 23.8, 19.7, 27.3],
    "tent": [24.8, 23.5, 33.0, 12.0, 31.8, 13.7, 10.8, 15.9, 16.2, 13.7, 7.9, 12.1, 22.0, 17.3, 24.2],
}
OFFICIAL_WRN28_MEAN = {"source": 43.5, "norm": 20.4, "tent": 18.6}


def cifar_reference(dataset: str) -> dict[str, float]:
    i = {"cifar10": 0, "cifar100": 1}[dataset]
    return {k: v[i] for k, v in CIFAR_C.items()}


def digits_reference(target: str) -> dict[str, float]:
    i = DIGIT_TARGETS.index(target)
    return {k: v[i] for k, v in DIGITS.items()}
