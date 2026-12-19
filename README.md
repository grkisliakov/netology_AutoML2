# NYC Taxi Fare Prediction — ML-пайплайн на больших данных

Прогноз базового тарифа жёлтого такси Нью-Йорка (`fare_amount`) по признакам,
известным в момент поездки. Локальное выполнение на одном узле (Apple M1),
PySpark + Parquet. Payment-компоненты (`total_amount`, `tip_amount`,
`tolls_amount`, `payment_type`, ...) в признаки **не** входят — это защита от
leakage: иначе модель «подглядывала» бы в целевой total.

## Данные

- Источник: NYC TLC Yellow Taxi Trip Records, 2024 (официальные monthly parquet;
  в репозитории загрузка идёт с зеркала Hugging Face `dknoxon/nyc-tlc-yellow-2024-25`,
  CC-BY-4.0, с фолбэком на официальный CDN TLC).
- Объём: 12 месяцев, **41.2 млн поездок**, 19 колонок.
- Файлы: raw Parquet **667 МБ** против ~4.2 ГБ в эквивалентном CSV
  (замер на срезе 200k строк: CSV в ~6 раз больше Parquet) — сжатие и колоночное
  хранение видны прямо на размере.
- После валидации и дедупликации: **35.1 млн строк** (silver/gold).
  Правила качества: `trip_distance>0`, `fare_amount>0` (в сырых TLC есть тарифы
  до −999 и $335k — отрезаны капы fare≤$500, distance≤150 миль, speed≤150 mph,
  длительность 1 мин–6 ч, pickup только в 2024). ETL завершается quality gate:
  падение, если границы нарушены.

## Архитектура (один узел)

```mermaid
flowchart LR
    A[TLC monthly Parquet<br/>data/raw, 667 MB] --> B[ETL: схема, касты,<br/>фильтры, дедуп]
    B --> C[Silver Parquet<br/>snappy, партиции year/month<br/>1.3 GB]
    C --> D[Gold Parquet<br/>без leakage-колонок<br/>502 MB]
    D --> E[Временной сплит<br/>train янв–окт / test ноя–дек]
    E --> F[LinearRegression<br/>one-hot зон]
    E --> G[RandomForest<br/>ordinal-коды зон]
    F --> H[metrics.json<br/>models/best_model]
    G --> H
    H --> I[Визуализации<br/>reports/figures]
```

Слои хранения: raw (как скачано) → silver (чистые типы + производные признаки:
час, день недели, длительность, средняя скорость) → gold (только model-safe
признаки + таргет). Партиционирование по `pickup_year/pickup_month`, сжатие
snappy. Кеширование: `silver.cache()` при подсчёте в ETL, `train_sample.cache()`
перед обучением обеих моделей.

## Почему фреймворк больших данных, а не pandas на одной машине

41.2M строк × 19 колонок в CSV-эквиваленте — ~4.2 ГБ; pandas читал бы всё в RAM
одной машины (>16 ГБ с промежуточными копиями при join/groupby), без
партиционирования, shuffle и масштабирования. PySpark: чтение по партициям
(год/месяц), перераспределение данных, кеширование промежуточного результата,
один и тот же код запускается на кластере без изменений. Хранение — medallion
Parquet-«озеро» (raw→silver→gold) вместо ClickHouse: задача пакетной аналитики
без онлайн-запросов покупателей; Parquet даёт колоночное сканирование только
нужных колонок, схему и партиции почти бесплатно.

## Почему обучение на 5% выборке

ETL и все агрегаты выполняются на **100% данных** (35.1M строк после очистки);
выборка применяется только на этапе фитирования. Обоснование эмпирическое —
кривая обучения на временной тестовой выборке (`reports/learning_curve.json`,
LinearRegression как дешёвый прокси):

| Доля train | Строк | RMSE | R² |
|---|---|---|---|
| 0.5% | 144 966 | 4.155 | 0.9378 |
| 1% | 289 642 | 4.128 | 0.9386 |
| **5%** | **1 443 860** | **4.119** | **0.9389** |
| 20% | 5 776 146 | 4.114 | 0.9390 |

Для линейной модели метрика вышла на плато: переход 5%→20% меняет RMSE
на 0.12%. Финальный выбор объёма сделан staged-прогоном
(`src/train_staged.py`, `reports/metrics_staged_full.json`): доли train
5%→10%→20%→40%→80%→100% на фиксированном тесте, остановка при
относительном улучшении RMSE < 0.5% между стадиями (стандартная ошибка
RMSE на тесте 312 880 строк — ~0.13%). Линейная модель остановилась
на 10% (улучшение 0.08%) и подтвердила плато на 100% (RMSE 4.112).
RandomForest рос примерно на 5% за удвоение до 40%, затем прирост
замедлился: 40%→80% — всего −0.94% RMSE (кривая выходит на плато),
а стадия 100% (28.9M строк) упала по OOM Java heap на узле 16 ГБ —
честная граница одного узла.

## Модель и результаты

Временной сплит без шаффла (train: pickup_date < 2024-11-01, test: ноя–дек,
фиксированная выборка 312 880 строк, seed=42). Полный staged-ряд
(`reports/metrics_staged_full.json`):

| Модель | Доля train | Строк train | RMSE | MAE | R² | Время |
|---|---|---|---|---|---|---|
| LinearRegression (one-hot) | 10% (early stop) | 2 886 851 | 4.12 | 1.83 | 0.939 | 6 c |
| LinearRegression | 100% | 28 877 886 | 4.11 | 1.82 | 0.939 | 182 c |
| **RandomForest, лучшая стадия** | **80%** | **23 101 505** | **1.85** | **0.61** | **0.988** | 2922 c |
| RandomForest, сохранённый артефакт | 40% | 11 555 283 | 1.87 | 0.62 | 0.987 | 1598 c |
| RandomForest | 100% | 28 877 886 | OOM | — | — | упал |

Рост RF по стадиям: 2.157 (5%) → 2.065 (10%) → 1.965 (20%) → 1.869 (40%)
→ 1.851 (80%) → OOM (100%). Артефакт `models/best_model` — стадия 40%:
скрипт писал модель только по завершении всех стадий, а 100% упала.

Нюансы Spark ML, найденные на практике и отражённые в `src/train.py`:
one-hot (~530 разреженных признаков) даёт OOM RandomForest на heap;
порядковые коды зон требуют `maxBins=300` (≥ числа значений зоны).

Визуализации (`reports/figures/`, по предсказаниям финальной модели):
predicted vs actual, распределение остатков, fare vs trip_distance.
Метрики: `reports/metrics.json`, `reports/metrics_staged_full.json`;
модель: `models/best_model`.

## Запуск

Требуется: Python 3.11, JDK 17 (на macOS: `brew install openjdk@17`), 8+ ГБ RAM.

```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17
export PATH="$JAVA_HOME/bin:$PATH"
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash run_pipeline.sh   # download → etl → train → visualize
```

Или по шагам: `.venv/bin/python src/download_data.py`, `src/etl.py`,
`src/train.py`, `src/visualize.py` (у каждого `--help` с параметрами путей).
Финальная модель из таблицы результатов получена staged-прогоном:
`src/train_staged.py` (5%→40%, ~51 мин на одном узле, пишет
`models/best_model` и `reports/metrics_staged_full.json`).

## Структура

```
src/download_data.py  — скачивание monthly parquet (skip существующих)
src/etl.py            — raw → silver → gold, фильтры, quality gate
src/train.py          — сплит, пайплайны моделей, метрики, сохранение
src/train_staged.py   — staged-обучение 5→40% с early stopping
src/visualize.py      — графики по predictions_sample.csv
src/spark_utils.py    — сессия Spark (local[*], 16 shuffle partitions)
run_pipeline.sh       — DAG из 4 стадий одной командой
data/                 — raw/silver/gold (не в git)
reports/, models/     — метрики, графики, обученная модель
```

## Ограничения

Выполнено локально на одной машине; в Yandex DataSphere/Object Storage
проект не переносился (осознанный выбор: скорость итераций; по ТЗ для
локальной машины допустим один узел вычислений). ETL — на полных данных;
лучшая стадия RF — 80% train (RMSE 1.85), сохранённый артефакт — 40%:
стадия 100% упала по OOM в Spark MLlib на узле 16 ГБ.
