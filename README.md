# ArXiv Classifier

## Задача

Классификатор научных статей по названию (title) и аннотации (abstract).
Сервис принимает текст статьи и возвращает топ-95% наиболее вероятных тематических категорий arxiv, отсортированных по убыванию вероятности.

**Демо:** https://huggingface.co/spaces/Ziyobek/arxiv-classifier

---

## Данные

**Источник:** [Cornell University arxiv dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) (Kaggle)

- Формат: JSON (одна запись на строку), ~2.3M статей
- Поля: `title`, `abstract`, `categories`
- Использовано: **300 000 статей** (случайная выборка)

**Предобработка:**
- Из поля `categories` извлекается верхнеуровневый префикс (например, `cs.LG` → `Computer Science`)
- Классы с менее чем 500 примерами отбрасываются
- Вход модели: `[TITLE] {title} [ABSTRACT] {abstract}`
- Разбивка: 80% train / 10% val / 10% test

**Итоговые классы (13 категорий):**

| Категория | Примеры подтегов | Примеров в train |
|-----------|-----------------|-----------------|
| Mathematics | math.CO, math.AG | ~58k |
| Astrophysics | astro-ph.GA, astro-ph.CO | ~41k |
| Condensed Matter | cond-mat.mes-hall | ~39k |
| High Energy Physics | hep-th, hep-ph | ~33k |
| Computer Science | cs.LG, cs.CV, cs.CL | ~18k |
| Physics | physics.optics | ~17k |
| Quantum Physics | quant-ph | ~12k |
| General Relativity | gr-qc | ~7k |
| Nuclear Physics | nucl-th, nucl-ex | ~6k |
| Nonlinear Sciences | nlin.CD | ~2.7k |
| Quantitative Biology | q-bio.NC | ~2.6k |
| Statistics | stat.ML, stat.ME | ~2.1k |
| Quantitative Finance | q-fin.ST | ~1.3k |

---

## Модель

**Базовая модель:** [allenai/scibert_scivocab_uncased](https://huggingface.co/allenai/scibert_scivocab_uncased)

SciBERT — BERT, предобученный на 1.14M научных статей (82% Computer Science, 18% Biomedicine). Выбран как наиболее подходящий для arxiv, так как доменные знания уже заложены в предобучение.

**Fine-tuning:**
- Добавлена классификационная голова (Linear: 768 → 13)
- Оптимизатор: AdamW
- Learning rate: 2e-5 с warmup (10% шагов) и linear decay
- Batch size: 32
- Максимальная длина токенов: 256
- Epochs: 5 (с early stopping, patience=2)
- Mixed precision: fp16

**Взвешенный loss:**

Из-за дисбаланса классов (Math: 58k vs Q-Finance: 1.3k) стандартный cross-entropy занижает качество на редких классах. Решение — взвешенный cross-entropy, где вес класса обратно пропорционален его частоте.

---

## Эксперименты и результаты

| Версия | Модель | Loss | Accuracy (test) | F1-macro (test) |
|--------|--------|------|-----------------|-----------------|
| v1 | SciBERT + standard CE | cross-entropy | 88.7% | 80.4% |
| v2 | SciBERT + weighted CE | weighted CE | 88.4% | 80.2% |

**Вывод:** взвешенный loss не дал прироста — accuracy и F1 немного снизились.
Причина: дисбаланс классов умеренный (40x между Math и Q-Finance), и модель и так неплохо справляется с редкими классами благодаря сильному предобучению SciBERT.
Для сдачи используем **v1** как финальную модель (уже загружена на HF Hub).


---

## Сервис

**Стек:** Gradio + HuggingFace Spaces (CPU Basic, бесплатный tier)

**Функциональность:**
- Ввод названия (обязательно) и аннотации (опционально)
- Если abstract не введён — классификация только по названию
- Вывод топ-95% категорий с визуальными прогресс-барами
- Показывает режим (название / название+abstract) и время инференса
- Примеры статей для быстрого тестирования
- Обработка пустого ввода с информативным сообщением
- Модель загружается один раз при старте сервера (нет задержки при повторных запросах)

**Скорость:** ~1–2 сек на CPU (модель 110M параметров)

