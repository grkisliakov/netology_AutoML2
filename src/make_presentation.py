"""Generate 6-slide presentation (PPTX) from project artifacts.
Edit STUDENT/GROUP before final submission.
"""
import json
import os

from pptx import Presentation
from pptx.util import Inches, Pt

STUDENT = "Кисляков Григорий"
GROUP = "РИМ-250920к"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    with open(os.path.join(ROOT, "reports", name)) as fh:
        return json.load(fh)


def add_slide(prs, title, bullets, picture=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    tx = slide.shapes.add_textbox(Inches(0.6), Inches(0.3), Inches(12), Inches(0.8))
    tf = tx.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    body = slide.shapes.add_textbox(Inches(0.6), Inches(1.2), Inches(7.2), Inches(5.5))
    tf = body.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = b
        p.font.size = Pt(18)
        p.space_after = Pt(10)
        p.level = 0
    if picture and os.path.exists(picture):
        slide.shapes.add_picture(picture, Inches(8.1), Inches(1.3), width=Inches(4.7))
    return slide


def main():
    staged_path = os.path.join(ROOT, "reports/metrics_staged_full.json")
    staged = load("metrics_staged_full.json" if os.path.exists(staged_path)
                  else "metrics_staged_40.json")
    profile = load("data_profile.json")
    rf = [s for s in staged["stages"]["random_forest"] if "rmse" in s]
    best = min(rf, key=lambda s: s["rmse"])
    lin_ok = [s for s in staged["stages"]["linear_regression"] if "rmse" in s]
    lin_last = lin_ok[-1]
    fig = lambda n: os.path.join(ROOT, "reports/figures", n)

    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)

    add_slide(prs, "Прогноз тарифа такси на больших данных", [
        "NYC TLC Yellow Taxi 2024 · PySpark + Parquet",
        f"Студент: {STUDENT} · Группа: {GROUP}",
        "Итоговый проект по автоматизации ML-пайплайна",
    ])
    add_slide(prs, "1. Задача и данные", [
        "Предсказать fare_amount в момент поездки",
        "Payment-компоненты исключены из признаков (leakage)",
        "41.2M поездок · 19 колонок · 667 МБ Parquet ≈ 4.2 ГБ в CSV",
        "После очистки: 35.1M строк, суммарный fare $679.5M",
        "В сырых TLC: тарифы до −$999 и $335k → доменные капы + quality gate",
    ], fig("monthly_trips.png"))
    add_slide(prs, "2. Архитектура и хранение", [
        "Medallion: raw → silver → gold (Parquet, snappy)",
        "Партиции pickup_year/month; gold — без leakage-колонок (502 МБ)",
        "ETL на 100% данных: схема, касты, фильтры, дедуп, признаки",
        "Обоснование: пакетная аналитика — ClickHouse избыточен",
        "Один узел локально (Apple M1, ARM JVM); код переносится на кластер",
    ], fig("architecture.png"))
    add_slide(prs, "3. Обработка больших данных", [
        "Тип файлов и схема: явные касты, union месяцев (allowMissingColumns)",
        "Сжатие: CSV в ~6× больше Parquet (замер на 200k строк)",
        "Кеширование: silver.cache(), train_sample.cache()",
        "DAG: download → etl → train → visualize (run_pipeline.sh)",
        "Визуальный контроль: динамика поездок по месяцам справа",
    ], fig("monthly_trips.png"))
    add_slide(prs, "4. Модель и staged-обучение", [
        f"LinearRegression: плато с 10% train, RMSE {lin_last['rmse']:.2f} (early stop)",
        "RandomForest по стадиям RMSE: " +
        " → ".join(f"{s['rmse']:.2f}" for s in rf),
        f"Лучшая RF: доля {best['frac']:.0%}, {best['train_rows']:,} строк, "
        f"RMSE {best['rmse']:.2f}, MAE {best['mae']:.2f}, R² {best['r2']:.3f}",
        "Стадия 100% — OOM на одном узле 16 ГБ; артефакт best_model = RF@40%",
        "Временной сплит: train янв–окт, тест ноя–дек (313k строк)",
        "One-hot для RF → OOM; ordinal-коды + maxBins=300",
    ], fig("predicted_vs_actual.png"))
    add_slide(prs, "5. Выводы для бизнеса", [
        f"Ошибка ~${best['mae']:.2f} при медианном тарифе ~$13.50 — "
        "пригодно для оценки поездки и аудита",
        "Staged-кривые показывают цену данных: линейная насыщается рано, "
        "RF — нет, прирост ~5% за удвоение",
        "Главный риск проекта — не модель, а качество исходных данных",
        "Следующий шаг: перенос на кластер Spark / Yandex DataSphere "
        "без изменения кода пайплайна",
    ], fig("fare_vs_distance.png"))

    outdir = os.path.join(ROOT, "report")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "Итоговый_проект_NYC_Taxi_презентация.pptx")
    prs.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
