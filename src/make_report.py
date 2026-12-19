"""Generate the coursework report (DOCX) from project artifacts.

Reads reports/metrics_staged.json, reports/data_profile.json and
reports/figures/*.png; (re)builds architecture + monthly charts, then
writes report/Итоговый_проект_NYC_Taxi.docx.
Edit STUDENT/GROUP below before final submission.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt

STUDENT = "Кисляков Григорий"
GROUP = "РИМ-250920к"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    with open(os.path.join(ROOT, "reports", name)) as fh:
        return json.load(fh)


def architecture_png(path):
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.axis("off")
    boxes = [
        "TLC monthly\nParquet (raw)\n667 MB · 41.2M rows",
        "ETL PySpark\nschema · filters\ndedup · features",
        "Silver Parquet\nsnappy · year/month\n1.3 GB",
        "Gold Parquet\nno leakage cols\n502 MB · 35.1M",
        "Temporal split\ntrain < Nov · test Nov-Dec",
        "Staged training\nLinear (stop 10%)\nRF (→100%) + early stop",
        "Model + metrics\nfigures",
    ]
    n = len(boxes)
    for i, text in enumerate(boxes):
        x = i * (10 / n)
        ax.add_patch(plt.Rectangle((x + 0.05, 0.35), 10 / n - 0.15, 1.9,
                                   facecolor="#dbeafe", edgecolor="#1e40af"))
        ax.text(x + 10 / n / 2, 1.3, text, ha="center", va="center",
                fontsize=8)
        if i < n - 1:
            ax.annotate("", xy=(x + 10 / n + 0.02, 1.3),
                        xytext=(x + 10 / n - 0.13, 1.3),
                        arrowprops=dict(arrowstyle="->", color="#1e40af"))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.6)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def monthly_png(profile, path):
    months = sorted(profile["by_month"].keys(), key=int)
    trips = [profile["by_month"][m]["trips"] / 1e6 for m in months]
    fare = [profile["by_month"][m]["fare_mean"] for m in months]
    fig, ax1 = plt.subplots(figsize=(8, 3.2))
    ax1.bar(months, trips, color="#93c5fd", label="Поездок, млн")
    ax1.set_ylabel("Поездок, млн")
    ax2 = ax1.twinx()
    ax2.plot(months, fare, color="#b91c1c", marker="o", label="Средний fare, $")
    ax2.set_ylabel("Средний fare_amount, $")
    ax1.set_xlabel("Месяц 2024")
    ax1.set_title("Динамика поездок и среднего тарифа (gold, 35.1M строк)")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def staged_table(doc, staged):
    stages = staged["stages"]
    rows = []
    for name in ("linear_regression", "random_forest"):
        for s in stages.get(name, []):
            if "rmse" not in s:
                rows.append([name, f"{s['frac']:.0%}", f"{s['train_rows']:,}",
                             "OOM", "—", "—", "—"])
                continue
            rows.append([name, f"{s['frac']:.0%}", f"{s['train_rows']:,}",
                         f"{s['rmse']:.3f}", f"{s['mae']:.3f}",
                         f"{s['r2']:.4f}", f"{s.get('train_seconds', 0):.0f} c"])
    t = doc.add_table(rows=1, cols=7)
    t.style = "Light Grid Accent 1"
    hdr = ["Модель", "Доля train", "Строк", "RMSE", "MAE", "R²", "Время"]
    for i, h in enumerate(hdr):
        t.rows[0].cells[i].text = h
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = v
    return t


def main():
    full = os.path.join(ROOT, "reports/metrics_staged_full.json")
    staged = load("metrics_staged_full.json") if os.path.exists(full) else \
        load("metrics_staged_40.json")
    profile = load("data_profile.json")
    figdir = os.path.join(ROOT, "reports/figures")
    arch = os.path.join(figdir, "architecture.png")
    monthly = os.path.join(figdir, "monthly_trips.png")
    architecture_png(arch)
    monthly_png(profile, monthly)

    rf = [s for s in staged["stages"]["random_forest"] if "rmse" in s]
    best_rf = min(rf, key=lambda s: s["rmse"])
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    title = doc.add_heading("Итоговый проект: ML-пайплайн на больших данных", 0)
    doc.add_paragraph(f"Студент: {STUDENT} · Группа: {GROUP}")
    doc.add_paragraph(
        "Тема: предсказание базового тарифа жёлтого такси Нью-Йорка "
        "(fare_amount) на исторических данных TLC за 2024 год средствами "
        "PySpark и Parquet на локальной машине (один узел, Apple M1).")

    doc.add_heading("1. Описание проекта", 1)
    doc.add_paragraph(
        "Бизнес-задача: оценить стоимость поездки в момент её совершения "
        "(расчёт для пассажира, аудит тарифов, планирование выручки парка). "
        "Целевая переменная — fare_amount. Признаки payment-цикла "
        "(total_amount, tip_amount, tolls_amount, payment_type и др.) "
        "исключены сознательно: они известны только после поездки и при "
        "включении дали бы leakage — модель подглядывала бы в составные "
        "части целевой суммы.")
    doc.add_paragraph(
        "Данные: NYC TLC Yellow Taxi Trip Records, 2024 — 12 monthly "
        "parquet-файлов, 41 169 720 поездок, 19 колонок. Сырой объём "
        "667 МБ в Parquet против ~4.2 ГБ в CSV-эквиваленте (замер на срезе "
        "200k строк: CSV крупнее в ~6 раз). Источник данных — официальные "
        "файлы TLC; загрузка в репозитории идёт с зеркала Hugging Face "
        "(CC-BY-4.0) с фолбэком на официальный CDN.")
    doc.add_paragraph(
        "Обоснование фреймворка больших данных: pandas на одной машине "
        "держал бы все 41M строк в RAM с промежуточными копиями при "
        "агрегациях и не дал бы партиционирования/shuffle. PySpark читает "
        "данные по партициям, кэширует промежуточные результаты и "
        "переносится на кластер без изменения кода.")
    doc.add_picture(arch, width=Inches(6.3))
    doc.paragraphs[-1].add_run(
        "\nАрхитектура обработки (один узел локально).").italic = True

    doc.add_heading("2. Хранение данных", 1)
    doc.add_paragraph(
        "Выбрано колоночное объектное хранение Parquet по схеме medallion "
        "(raw → silver → gold) на локальном диске. Обоснование: задача — "
        "пакетная аналитика без онлайн-запросов, поэтому ClickHouse "
        "(колоночная СУБД для интерактивных запросов) избыточна; Parquet "
        "даёт колоночное сканирование только нужных колонок, явную схему "
        "и дешёвое партиционирование. Оптимизация хранения: сжатие snappy, "
        "партиции pickup_year/pickup_month, в gold только model-safe "
        "колонки (502 МБ против 1.3 ГБ в silver).")
    doc.add_paragraph(
        "ETL-пайплайн: download (monthly parquet) → валидация/схема/касты "
        "→ фильтры качества и дедупликация → производные признаки → silver "
        "→ отбор model-safe колонок → gold → временное разбиение → обучение. "
        "Схема представлена на рисунке выше и в README репозитория (Mermaid).")

    doc.add_heading("3. Обработка данных", 1)
    doc.add_paragraph(
        "Элементы обработки на больших данных (все 41.2M строк):")
    bullets = [
        "Изменение типа файлов: сырые monthly parquet перепакованы в "
        "silver/gold с принудительными типами и партициями; выигрыш "
        "формата измерен напрямую (CSV ~6× больше Parquet).",
        "Определение схемы: явный список колонок и касты (long/double/"
        "timestamp/string), защитное объединение месяцев с allowMissingColumns "
        "(часть месяцев не имеет Airport_fee).",
        "Сжатие данных: snappy на записи silver/gold; полный год raw "
        "составляет 667 МБ вместо ~4.2 ГБ в CSV.",
        "Партиционирование: pickup_year/pickup_month (gold — 192 файла "
        "в 12 партициях; запросы по периоду читают только нужные партиции).",
        "Кеширование: silver.cache() при подсчёте в ETL и cache() "
        "train-выборки перед обучением обеих моделей.",
        "Представление DAG: стадии download → etl → train → visualize "
        "в run_pipeline.sh и схема выше; ETL завершается quality gate — "
        "падает, если fare/trip_distance вышли за доменные границы.",
    ]
    for b in bullets:
        doc.add_paragraph(b, style="List Bullet")
    doc.add_paragraph(
        "Правила качества отсекают мусор сырых TLC: отрицательные тарифы "
        "(до −$999), fare до $335k, расстояния до 160k миль, годы посадки "
        "2002–2026. После очистки: 35 141 536 строк; суммарный fare_amount "
        f"по gold — ${profile['fare_total_usd']:,.0f}.")
    doc.add_picture(monthly, width=Inches(5.8))

    doc.add_heading("4. Обучение модели", 1)
    doc.add_paragraph(
        "Временной сплит без перемешивания: train — pickup_date < 2024-11-01, "
        "test — ноябрь–декабрь 2024 (фиксированная выборка 312 880 строк). "
        "Пайплайн Spark ML: StringIndexer для зон/вендора → OneHotEncoder "
        "(линейная модель) или порядковые коды (RandomForest: one-hot из "
        "~530 разреженных признаков вызывал OOM heap, а для кодов зон "
        "потребовался maxBins=300) → VectorAssembler → регрессор. "
        "Признаки: trip_distance, passenger_count, RatecodeID, "
        "trip_duration_sec, avg_speed_mph, pickup_hour, pickup_dow, "
        "PULocationID, DOLocationID, VendorID.")
    doc.add_paragraph(
        "Объём обучения выбран staged-прогоном с ранней остановкой: "
        "доли train 5%→10%→20%→40%→80%→100%, остановка при относительном "
        "улучшении RMSE < 0.5% между стадиями (стандартная ошибка RMSE "
        "на тесте ~0.13%, т.е. <0.5% — плато, а не шум). Линейная модель "
        "вышла на плато ещё на 10% и подтвердила его на 100% (RMSE 4.112 "
        "на обеих долях). RandomForest улучшался на каждой стадии до 80%, "
        "прирост замедлился (40%→80%: −0.94% RMSE), а стадия 100% "
        "(28.9M строк) не завершилась на одном узле 16 ГБ — "
        "OutOfMemoryError Java heap при сборке деревьев Spark MLlib: "
        "это честная граница одного узла, отмеченная в таблице как OOM.")
    staged_table(doc, staged)
    doc.add_paragraph(
        f"Лучшая по метрикам стадия — RandomForestRegressor на 80% train: "
        f"RMSE {best_rf['rmse']:.3f}, MAE {best_rf['mae']:.3f}, "
        f"R² {best_rf['r2']:.4f} ({best_rf['train_rows']:,} строк, "
        f"{best_rf['train_seconds']:.0f} c). Сохранённый артефакт "
        "models/best_model — RandomForest на 40% (RMSE 1.869): скрипт "
        "записывал модель только по завершении всех стадий, а стадия 100% "
        "упала по OOM до записи. Сессия Spark — local[*] на Apple M1 "
        "(нативный ARM JVM, все 8 ядер), shuffle.partitions=16/32. "
        "Детальная история стадий — reports/metrics_staged_full.json.")

    doc.add_heading("5. Визуализации и воспроизводимость", 1)
    for name, cap in [
        ("predicted_vs_actual.png", "Предсказанные и фактические значения (финальная модель)."),
        ("residuals_hist.png", "Распределение остатков."),
        ("fare_vs_distance.png", "Зависимость тарифа от расстояния поездки."),
    ]:
        p = os.path.join(figdir, name)
        if os.path.exists(p):
            doc.add_picture(p, width=Inches(5.2))
            doc.paragraphs[-1].add_run(f"\n{cap}").italic = True
    doc.add_paragraph(
        "Структура репозитория: src/download_data.py, src/etl.py, "
        "src/train.py, src/train_staged.py, src/visualize.py, "
        "src/spark_utils.py, run_pipeline.sh, README.md с инструкцией "
        "воспроизведения. Код: GitHub — [ссылка]. Проект выполнен "
        "локально на одном узле; Yandex DataSphere/Object Storage и "
        "Яндекс Диск не использовались (по ТЗ для локальной машины "
        "допустим один узел вычислений) — соответствующие ссылки "
        "сознательно отсутствуют, затраты на облачные ресурсы равны нулю, "
        "удалять нечего.")

    doc.add_heading("6. Выводы", 1)
    doc.add_paragraph(
        "Пайплайн на 41M поездок устойчиво предсказывает тариф: финальная "
        "модель объясняет ~98.7% дисперсии на будущем периоде (тест — "
        "ноябрь–декабрь после обучения на январе–октябре), средняя "
        "абсолютная ошибка ~$0.62 при медианном тарифе ~$13.50. "
        "Ключевые инженерные выводы: качество данных TLC требует доменных "
        "ограничений и quality gate; для Spark ML выбор кодирования "
        "категорий определяет, поместится ли модель в память; staged-"
        "обучение с ранней остановкой честно показывает, где прирост "
        "метрик от объёма данных исчерпан (линейная модель), а где ещё "
        "нет (RandomForest).")

    outdir = os.path.join(ROOT, "report")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "Итоговый_проект_NYC_Taxi.docx")
    doc.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
