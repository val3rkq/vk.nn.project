# Модели в проде: test-time adaptation (Tent)

Адаптация модели к изменившимся входным данным во время использования, без размеченных ответов.

**Статья:** Wang et al. *Tent: Fully Test-time Adaptation by Entropy Minimization*, ICLR 2021 — [arXiv:2006.10726](https://arxiv.org/abs/2006.10726), [официальный код](https://github.com/DequanWang/tent).

## Команда и роли

| Участник | Папка | Задача |
|---|---|---|
| val3rkq | [`val3rkq/tent_reproduction.ipynb`](val3rkq/tent_reproduction.ipynb) | полная репродукция статьи |
| shadow_rainger | [`shadow_rainger/experiments.ipynb`](shadow_rainger/experiments.ipynb) | своя модификация поверх Tent |
| bunny_qwq | [`bunny_qwq/experiments.ipynb`](bunny_qwq/experiments.ipynb) | своя модификация поверх Tent |

Открыть в Colab:
[val3rkq](https://colab.research.google.com/github/val3rkq/vk.nn.project/blob/main/val3rkq/tent_reproduction.ipynb) ·
[shadow_rainger](https://colab.research.google.com/github/val3rkq/vk.nn.project/blob/main/shadow_rainger/experiments.ipynb) ·
[bunny_qwq](https://colab.research.google.com/github/val3rkq/vk.nn.project/blob/main/bunny_qwq/experiments.ipynb)

## Структура

```
src/                     общий код (импортируется из всех ноутбуков)
  env.py                 Colab + Google Drive: монтирование, пути
  checkpoint.py          чекпоинты обучения (resume) и кэш результатов на Drive
  data.py                CIFAR-10/100, CIFAR-10/100-C, SVHN/MNIST/USPS/MNIST-M, ImageNet-C
  models.py              ResNet-26 (как в TTT/Tent), WRN-28-10 RobustBench, ResNet-50
  train.py               обучение source-модели
  tta/                   методы: source, norm (BN), pl (pseudo-label), tent, oracle
  evaluate.py            online/offline-протокол, свипы по corruption/severity, таблицы
  analysis.py            признаки (Fig. 7), бининг энтропии (Fig. 1)
  paper.py               числа из статьи для сравнения
val3rkq/ shadow_rainger/ bunny_qwq/   по одному ноутбуку на участника
```

## Запуск в Colab

1. Открыть ноутбук по ссылке выше, `Runtime → Change runtime type → T4 GPU`.
2. Если репозиторий приватный: `Secrets` (ключик слева) → добавить `GITHUB_TOKEN` (fine-grained token с read-доступом к репо) и включить доступ ноутбуку.
3. `Runtime → Run all`. Первая ячейка клонирует репозиторий в `/content/vk.nn.project` (при следующих запусках делает `git pull`), ставит зависимости и монтирует Google Drive.
4. Изменения ноутбука сохранять в GitHub: `File → Save a copy in GitHub` (или скачать `.ipynb` и закоммитить).

### Что хранится на Google Drive (`MyDrive/vk.nn.project/`)

```
data/                 архивы CIFAR-10-C / CIFAR-100-C (~2.9 ГБ каждый) — качаются один раз
checkpoints/          resnet26_w1_cifar10/{last,best,final}.pt и т. п.
results/<member>/     results.json — результат каждого прогона, summary.csv
figures/<member>/     графики
```

* **Обучение source-модели** сохраняет `last.pt` после каждой эпохи (модель, оптимизатор, scheduler, GradScaler, RNG, история). Если Colab отключился — перезапустите ноутбук, обучение продолжится с последней эпохи. После окончания пишется `final.pt`, и дальше модель просто загружается.
* **Результаты экспериментов** пишутся в `results.json` сразу после каждого прогона (метод × corruption × severity). При перезапуске посчитанное пропускается. Пересчитать: `STORE.delete("c10/tent/")`.
* Датасеты распаковываются на локальный диск Colab (`/content/data`) — чтение с Drive медленное.

### Общие чекпоинты для команды

Чтобы не обучать source-модели трижды: val3rkq расшаривает папку `vk.nn.project` на Drive (редактор), остальные делают «Добавить ярлык на Диск» в корень «Моего диска». Тогда у всех `MyDrive/vk.nn.project/` указывает на одну папку: модели и архивы общие, результаты — в своих `results/<member>/`. Без шаринга всё тоже работает, просто у каждого будет свой кэш.

## Что воспроизводится (val3rkq)

| Эксперимент | Статья |
|---|---|
| CIFAR-10-C / CIFAR-100-C, severity 5, R-26: Source, BN, PL (с подбором порога), Tent — offline | Table 2 |
| ошибка по типам corruption'ов (уровни 1–5) и на чистых данных — online | аналог Fig. 5 |
| SVHN → MNIST / MNIST-M / USPS (1 и 10 эпох), online vs offline, адаптация на target train, провал MNIST → SVHN | Table 3, Sec. 4.2–4.3 |
| энтропия ↔ ошибка, энтропия ↔ loss, ΔH ↔ ΔL на CIFAR-100-C | Fig. 1, 2, 6 |
| абляция модуляции: без обновления нормализации / без transformation / только последний слой / все θ | Sec. 4.3 |
| признаки source / BN / Tent / oracle vs reference | Fig. 7 |
| batch size, lr, шаги, episodic (в статье нет) | — |
| ImageNet-C, R-50 (опционально, нужен датасет) | Sec. 4.1, Fig. 5 |
| WRN-28-10 из RobustBench — сверка с README официального кода (опционально) | официальный код |

Не воспроизводятся: RG, UDA-SS, TTT (не fully test-time: нужны source-данные / изменение обучения — их числа приведены для ориентира), сегментация GTA→Cityscapes, VisDA-C и SAN/MDEQ (тяжело для Colab).

Протокол как в статье (Sec. 4) и официальном коде: CIFAR и digits — Adam, lr 1e-3, batch 128; ImageNet — SGD momentum 0.9 (nesterov, как в `conf.py`), lr 2.5e-4, batch 64; один шаг на батч; порядок тестовых данных перемешан и общий для методов; сброс к source на каждый (corruption, severity). Table 2 и Table 3 — **offline** (эпоха обновлений, затем повторный инференс), ImageNet-C 44.0% — online. Сохраняются обе ошибки.

Числа статьи для сравнения — в [`src/paper.py`](src/paper.py) (сверены с PDF arXiv:2006.10726v3 и README официального репозитория). Не указаны в статье и выбраны нами: ширина R-26 (`WIDTH = 1`, архитектура из TTT), рецепт обучения source-моделей, параметры, которые обновляет PL (те же γ, β, что у Tent).

## Идеи для модификаций (shadow_rainger, bunny_qwq)

Все — на том же протоколе (CIFAR-10-C, severity 5, batch 128), сравнение с Tent из ноутбука val3rkq:

* **Continual TTA:** не сбрасывать модель между corruption'ами (`sweep(..., reset_each=False)`). Копится ли ошибка, и помогает ли стохастический сброс части весов к source?
* **Маленькие батчи:** batch 1–16 ломают BN-статистики. Смесь статистик source и теста (`μ = α·μ_src + (1-α)·μ_test`) или замена BN на GroupNorm/LayerNorm.
* **Фильтрация по энтропии:** обновлять только по уверенным примерам и/или взвешивать loss (идея EATA/SAR).
* **Другие лоссы без меток:** entropy + diversity (как в SHOT), consistency между аугментациями (MEMO), soft pseudo-labels.
* **Что обновлять:** только первые/последние BN-слои; LoRA-адаптеры вместо γ, β.
* **Label shift / несбалансированный поток:** сортированный по классам поток — как ведут себя BN и Tent.

Новый метод удобно делать подклассом `src.tta.TTAMethod` (шаблон — в ноутбуках участников), общий код класть в `src/`.

## Локальный запуск

```bash
pip install -r requirements.txt
jupyter lab   # открыть ноутбук; данные/чекпоинты будут в ./artifacts (или в $VKNN_ROOT)
```
