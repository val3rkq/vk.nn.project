"""Общий код проекта: воспроизведение Tent (arXiv:2006.10726) и эксперименты поверх него.

Модули:
    env         — Colab / Google Drive / локальные пути
    checkpoint  — чекпоинты обучения и кэш результатов на Drive (resume после падения сессии)
    data        — CIFAR-10/100, CIFAR-10/100-C, цифры (SVHN/MNIST/USPS/MNIST-M), ImageNet-C
    models      — ResNet-26 (как в TTT/Tent), WRN-28-10 из RobustBench, ResNet-50 ImageNet
    train       — обучение source-модели с чекпоинтами
    tta         — методы test-time адаптации: Source, BN (norm), PL, Tent
    evaluate    — прогон потока тестовых батчей, свипы по corruption/severity, таблицы
    paper       — числа из статьи для сравнения
"""
