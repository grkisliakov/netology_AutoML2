"""Train fare_amount regression models on the gold dataset.

Temporal split: train = pickup_date < 2024-11-01, test = pickup_date >= 2024-11-01.
Seeded sampling (default 5% of each side) keeps single-node local[*] runs fast.
Compares LinearRegression vs RandomForestRegressor, writes metrics.json,
predictions_sample.csv and the best PipelineModel.
"""
import argparse
import json
import os
import sys
import time

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.sql.functions import col, lit, to_date

from spark_utils import get_spark

TARGET = "fare_amount"
CATEGORICAL_COLS = ["PULocationID", "DOLocationID", "VendorID"]
NUMERIC_COLS = [
    "trip_distance",
    "passenger_count",
    "RatecodeID",
    "trip_duration_sec",
    "avg_speed_mph",
    "pickup_hour",
    "pickup_dow",
]
FEATURES = NUMERIC_COLS + CATEGORICAL_COLS
EXCLUDED_LEAKAGE = [
    "total_amount",
    "tip_amount",
    "tolls_amount",
    "extra",
    "mta_tax",
    "improvement_surcharge",
    "congestion_surcharge",
    "Airport_fee",
    "payment_type",
    "store_and_fwd_flag",
]
SPLIT_DATE = "2024-11-01"
MAX_PREDICTION_ROWS = 10000


def build_pipeline(model, use_onehot=True):
    indexers = [
        StringIndexer(
            inputCol=c, outputCol=f"{c}_idx", handleInvalid="skip"
        )
        for c in CATEGORICAL_COLS
    ]
    stages = list(indexers)
    if use_onehot:
        # Linear model: one-hot zones (sparse, fine for linear algebra).
        stages.append(
            OneHotEncoder(
                inputCols=[f"{c}_idx" for c in CATEGORICAL_COLS],
                outputCols=[f"{c}_ohe" for c in CATEGORICAL_COLS],
                handleInvalid="keep",
            )
        )
        cat_cols = [f"{c}_ohe" for c in CATEGORICAL_COLS]
    else:
        # Tree model: ordinal zone codes. One-hot (~530 sparse dims) made
        # RandomForestRegressor OOM on the JVM heap; trees split repeatedly
        # on the ordinal codes instead.
        cat_cols = [f"{c}_idx" for c in CATEGORICAL_COLS]
    stages.append(
        VectorAssembler(inputCols=NUMERIC_COLS + cat_cols, outputCol="features")
    )
    stages.append(model)
    return Pipeline(stages=stages)


def evaluate(pred_df):
    out = {}
    for metric in ("rmse", "mae", "r2"):
        ev = RegressionEvaluator(
            labelCol=TARGET, predictionCol="prediction", metricName=metric
        )
        out[metric] = float(ev.evaluate(pred_df))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Train fare_amount models")
    parser.add_argument("--gold", default="data/gold")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--train-sample-frac", type=float, default=0.05)
    parser.add_argument("--test-sample-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.reports_dir, exist_ok=True)

    spark = get_spark("nyc-tlc-train")
    spark.sparkContext.setLogLevel("WARN")
    try:
        gold = spark.read.parquet(args.gold)
        cutoff = to_date(lit(SPLIT_DATE))

        train_full = gold.filter(col("pickup_date") < cutoff)
        test_full = gold.filter(col("pickup_date") >= cutoff)

        train_sample = train_full.sample(
            withReplacement=False, fraction=args.train_sample_frac, seed=args.seed
        ).cache()
        test_sample = test_full.sample(
            withReplacement=False, fraction=args.test_sample_frac, seed=args.seed
        ).cache()

        train_rows = train_sample.count()
        test_rows = test_sample.count()
        print(f"train rows: {train_rows}, test rows: {test_rows}")

        models = {
            "linear_regression": LinearRegression(
                featuresCol="features", labelCol=TARGET, maxIter=100
            ),
            "random_forest": RandomForestRegressor(
                featuresCol="features",
                labelCol=TARGET,
                numTrees=50,
                maxDepth=12,
                maxBins=300,  # zone ordinal codes have ~263 distinct values
                seed=args.seed,
            ),
        }

        results = {}
        predictions = {}
        fitted = {}
        for name, estimator in models.items():
            print(f"--- fitting {name} ---")
            pipeline = build_pipeline(
                estimator, use_onehot=(name == "linear_regression")
            )
            t0 = time.perf_counter()
            model = pipeline.fit(train_sample)
            train_seconds = time.perf_counter() - t0
            pred = model.transform(test_sample).cache()
            pred_count = pred.count()
            m = evaluate(pred)
            m["train_seconds"] = round(float(train_seconds), 3)
            results[name] = m
            predictions[name] = pred
            fitted[name] = model
            print(
                f"{name}: rmse={m['rmse']:.2f} mae={m['mae']:.2f} "
                f"r2={m['r2']:.4f} train_seconds={m['train_seconds']}"
            )
            if pred_count != test_rows:
                print(f"[warn] {name}: prediction rows {pred_count} != test rows {test_rows}")

        best = min(results, key=lambda n: results[n]["rmse"])
        print(f"best model: {best} (lowest RMSE)")

        best_path = os.path.join(args.models_dir, "best_model")
        fitted[best].write().overwrite().save(best_path)
        print(f"saved best model to {best_path}")

        metrics = {
            "models": results,
            "best": best,
            "train_rows": int(train_rows),
            "test_rows": int(test_rows),
            "target": TARGET,
            "features": FEATURES,
            "encoding": {
                "linear_regression": "StringIndexer + OneHotEncoder",
                "random_forest": "StringIndexer ordinal codes (one-hot OOM)",
            },
            "excluded_leakage": EXCLUDED_LEAKAGE,
            "split": {
                "type": "temporal",
                "train_filter": f"pickup_date < {SPLIT_DATE}",
                "test_filter": f"pickup_date >= {SPLIT_DATE}",
                "train_sample_frac": args.train_sample_frac,
                "test_sample_frac": args.test_sample_frac,
                "seed": args.seed,
            },
        }
        metrics_path = os.path.join(args.reports_dir, "metrics.json")
        with open(metrics_path, "w") as fh:
            json.dump(metrics, fh, indent=2)
        print(f"wrote {metrics_path}")

        pred_cols = [
            TARGET,
            "prediction",
            "pickup_date",
            "trip_distance",
            "pickup_hour",
        ]
        pred_pd = (
            predictions[best]
            .select(*pred_cols)
            .limit(MAX_PREDICTION_ROWS)
            .toPandas()
        )
        pred_path = os.path.join(args.reports_dir, "predictions_sample.csv")
        pred_pd.to_csv(pred_path, index=False)
        print(f"wrote {pred_path} ({len(pred_pd)} rows)")

        for p in predictions.values():
            p.unpersist()
        train_sample.unpersist()
        test_sample.unpersist()
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
