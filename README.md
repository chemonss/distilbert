# ДЗ №1 — Анализ производительности DistilBERT на CPU

**Модель:** `distilbert/distilbert-base-uncased-finetuned-sst-2-english`  
**Задача:** бинарная классификация тональности англоязычных отзывов о фильмах (SST-2)  
**Аппаратная платформа:** AMD Ryzen 7 4800H, 8 физических ядер / 16 потоков, 15.4 ГБ памяти, доступной системе согласно диспетчеру задач, Windows, только CPU  
**Режим:** онлайн-инференс, batch size = 1, FP32.

## Исследовательский вопрос
Какие операции DistilBERT являются наиболее затратными при CPU-инференсе и какие изменения могут снизить задержку при сохранении приемлемого качества классификации?

## Установка в PowerShell (Windows)

1. Убедиться, что установлен Python 3.11 (`py -0p`).
2. Открыть папку проекта в VS Code (`code .`).
3. Выполнить:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Рекомендуемая среда VS Code: выбрать интерпретатор `.venv/Scripts/python.exe` (Python: Select Interpreter). Для ноутбука — выбрать его же в качестве ядра Jupyter.

## Первые запуски

```powershell
.\.venv\Scripts\python.exe src\01_inspect_model.py
.\.venv\Scripts\python.exe src\02_benchmark_cpu.py --threads 4 --repeats 30 --warmup 10
.\.venv\Scripts\python.exe src\03_profile_cpu.py --threads 4 --length 128
.\.venv\Scripts\python.exe -m pip freeze > results\environment.txt
```

При первом запуске необходим интернет для скачивания модели с Hugging Face. Модель загрузится в локальный кеш.

## Методология

- Базовая модель: FP32, PyTorch, CPU, `eval()` и `torch.inference_mode()`.
- Длины последовательностей: 32, 64, 128, 256 токенов.
- Размер пакета: 1, чтобы оценивать задержку одного онлайн-запроса.
- Скрипт бенчмарка использует **синтетические токены** с заполненной маской, чтобы точно регулировать длину и измерять только вычислительный граф; это **не тест качества** и не измерение времени токенизации.
- Время токенизации и постобработки надо измерить отдельно при исследовании полного конвейера.
- Для числа потоков следует провести отдельную серию (1, 2, 4, 8, 16) без параллельно работающих ресурсоёмких программ.
- `torch.profiler` предназначен для поиска узких мест. Измеренное им время нельзя напрямую использовать как честную latency: профилирование вносит накладные расходы.
- Нельзя переносить результаты на иное оборудование без оговорки.

## Структура

- `notebooks/01_distilbert_intro.ipynb` — интерактивный первый запуск и изучение архитектуры.
- `src/01_inspect_model.py` — загрузка модели, число параметров, первый вывод.
- `src/02_benchmark_cpu.py` — воспроизводимый бенчмарк задержки на CPU (пишет CSV и JSON).
- `src/03_profile_cpu.py` — PyTorch Profiler (пишет текстовый отчёт).
- `report/report.md` — заготовка отчёта по семи разделам ТЗ.
- `results/` — сюда попадут реальные измерения.

## Источники

- [Checkpoint и model card](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)
- [Конфигурация DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/blob/main/config.json)
- [Документация torch.profiler](https://docs.pytorch.org/docs/stable/profiler.html)
- [Установка PyTorch](https://pytorch.org/get-started/locally/)

Все результаты замеров и выводы о bottleneck заполняются **после запуска**; числа не следует выдумывать.
