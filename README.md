# NYC Taxi Fare Prediction — ML-пайплайн на больших данных (локально, PySpark)

> Статус: MVP в разработке. Полная документация — после обучения модели.

## Задача
Предсказание базового тарифа поездки (`fare_amount`) жёлтого такси Нью-Йорка
по известным до/во время поездки признакам. Целевые payment-компоненты
(`total_amount`, `tip_amount`, `tolls_amount`, ...) в признаки **не** входят
(защита от leakage).

## Стек
- Python 3.11, JDK 17, PySpark 3.5.3 (один узел, `local[*]`)
- Хранение: Parquet (snappy), партиции по году/месяцу
- Данные: NYC TLC Yellow Taxi Trip Records, 2024 (12 месяцев, ~40 млн поездок)

## Запуск (черновик, уточняется по мере готовности)
```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17
export PATH="$JAVA_HOME/bin:$PATH"
.venv/bin/python src/download_data.py
.venv/bin/python src/etl.py
.venv/bin/python src/train.py
.venv/bin/python src/visualize.py
```
