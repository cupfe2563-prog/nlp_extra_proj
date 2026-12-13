# Повторение экспериментов

## Пересчёт без API-ключа

Из корня проекта пересчитайте [метрики](../reports/training/comparison.csv) и [устойчивость](../reports/robustness/metrics.csv) по сохранённым прогнозам. После установки зависимостей сеть нужна только для загрузки недостающих `public.parquet` и `evaluate.py` в `data/raw/official/`.

```bash
uv sync --frozen --no-dev
uv run --no-sync python -m llm_detector.data official
uv run --no-sync python -m llm_detector.train prepare
uv run --no-sync python -m llm_detector.train evaluate
uv run --no-sync python -m llm_detector.robustness_data prepare
uv run --no-sync python -m llm_detector.robustness evaluate
```

Для проверки [гибрида](../data/experiments/predictions/public_hybrid_oof.csv) используйте OOF-прогнозы. Часть моделей в `predict.py` обучалась на публичных страницах.

```bash
uv run --no-sync python data/raw/official/evaluate.py --labels data/raw/official/public.parquet --predictions data/experiments/predictions/public_hybrid_oof.csv --n_boot 0
```

## Повторное обучение

После подготовки данных `encode` загрузит [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3), а `fit` заменит локальные веса.

```bash
uv sync --frozen --extra training
uv run --no-sync python -m llm_detector.train encode
uv run --no-sync python -m llm_detector.train fit
uv run --no-sync python -m llm_detector.train evaluate
uv run --no-sync python -m llm_detector.robustness logo
uv run --no-sync python -m llm_detector.robustness predict
uv run --no-sync python -m llm_detector.robustness evaluate
```

## Веб-срез

```bash
uv run --no-sync python -m llm_detector.data download
uv run --no-sync python -m llm_detector.data prepare
uv run --no-sync python -m llm_detector.data audit
uv run --no-sync python -m llm_detector.prevalence
uv run --no-sync python -m llm_detector.plots
```

## Новые запросы к моделям

Задайте `KILO_API_KEY` в [`.env`](../.env.example). Ответы могут отличаться и заменят сохранённые результаты. После перерыва повторите команду. Кеш находится в `data/generated/cache/`.

- **Корпус.** Между `data prepare` и `data audit` запустите `uv run --no-sync python -m llm_detector.generate`. Затем повторите подготовку данных и обучение.
- **Судья.** Перед `train evaluate` запустите `uv run --no-sync python -m llm_detector.judge`.
- **Варианты текстов.** Перед `robustness predict` выполните следующий блок.

```bash
uv run --no-sync python -m llm_detector.robustness_data sources
uv run --no-sync python -m llm_detector.generate --robustness
uv run --no-sync python -m llm_detector.robustness_data prepare
uv run --no-sync python -m llm_detector.judge --robustness
```
