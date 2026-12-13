# Детектор LLM-текстов

Детектор объединяет символьный TF-IDF и градиентный бустинг. Работает на CPU без API. Нужны Python 3.12 и uv. [Веса](models/classifiers/) входят в проект.

```bash
uv sync --frozen --no-dev
uv run --no-sync python predict.py --input input.jsonl --output predictions.csv
```

В [JSONL](data/raw/official/sample_input.jsonl) (UTF-8) каждая строка содержит уникальный ID и текст, например `{"id":"1","text":"Текст страницы"}`. В CSV (`id,score,pred`) метка `pred=1` означает, что детектор счёл текст сгенерированным.

[4 113 страниц за 37,2 с](reports/training/inference_check.json) на Apple M5 с 16 ГБ памяти.

[Отчёт](docs/report.md) · [Корпус](data/processed/corpus.parquet) · [Карточка данных](docs/data_card.md) · [Повторение экспериментов](docs/reproduce.md) · [Задание](docs/assignment.txt)
