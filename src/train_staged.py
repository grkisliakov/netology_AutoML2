"""Staged training with early stopping on data volume.

Fits LinearRegression and RandomForestRegressor on successively larger
train fractions (default 5% -> 10% -> 20% -> 40% of the pre-2024-11-01
period), evaluating each stage on a FIXED temporal test sample
(nov-dec 2024, 5%, seed=42: 312,880 rows).

Early stopping rule (per model): stop scaling up when the relative RMSE
improvement over the previous stage is < --min-improvement (default 0.5%).
On a 313k-row test set the RMSE standard error is ~0.13%, so a <0.5%
gain is a plateau, not noise. The best stage's fitted pipeline per model
is kept; the overall best (lowest RMSE) is saved to models/best_model
and the full history goes to reports/metrics_staged.json.
"""
import argparse
import json
import os
import sys
import time

from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.sql.functions import col, lit, to_date

from spark_utils import get_spark
from train import build_pipeline, evaluate, TARGET, SPLIT_DATE


def make_models(seed, num_trees):
    return {
        "linear_regression": LinearRegression(
            featuresCol="features", labelCol=TARGET, maxIter=100
        ),
        "random_forest": RandomForestRegressor(
            featuresCol="features",
            labelCol=TARGET,
            numTrees=num_trees,
            maxDepth=12,
            maxBins=300,
            seed=seed,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Staged training w/ early stopping")
    parser.add_argument("--gold", default="data/gold")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--fractions", default="0.05,0.10,0.20,0.40")
    parser.add_argument("--test-sample-frac", type=float, default=0.05)
    parser.add_argument("--min-improvement", type=float, default=0.005)
    parser.add_argument("--num-trees", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fractions = [float(f) for f in args.fractions.split(",")]
    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.reports_dir, exist_ok=True)

    spark = get_spark(
        "nyc-tlc-train-staged", driver_memory="8g", shuffle_partitions="32"
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        gold = spark.read.parquet(args.gold)
        cutoff = to_date(lit(SPLIT_DATE))
        train_full = gold.filter(col("pickup_date") < cutoff)
        test_sample = gold.filter(col("pickup_date") >= cutoff).sample(
            withReplacement=False, fraction=args.test_sample_frac, seed=args.seed
        ).cache()
        test_rows = test_sample.count()
        print(f"fixed test rows: {test_rows}", flush=True)

        history = {}          # name -> [stage dicts]
        best_fitted = {}      # name -> (model, rmse)
        stopped = {}          # name -> bool
        prev_rmse = {}

        for frac in fractions:
            active = [n for n in make_models(args.seed, args.num_trees)
                      if not stopped.get(n, False)]
            if not active:
                print("all models stopped, no further stages", flush=True)
                break
            train_sample = train_full.sample(
                withReplacement=False, fraction=frac, seed=args.seed
            ).cache()
            train_rows = train_sample.count()
            print(f"=== stage frac={frac} train_rows={train_rows} "
                  f"active={active} ===", flush=True)
            models = make_models(args.seed, args.num_trees)
            for name in active:
                pipeline = build_pipeline(
                    models[name], use_onehot=(name == "linear_regression")
                )
                t0 = time.perf_counter()
                fitted = pipeline.fit(train_sample)
                dt = time.perf_counter() - t0
                pred = fitted.transform(test_sample).cache()
                pred_count = pred.count()
                m = evaluate(pred)
                pred.unpersist()
                m.update({
                    "frac": frac, "train_rows": int(train_rows),
                    "train_seconds": round(float(dt), 1),
                    "pred_rows": int(pred_count),
                })
                history.setdefault(name, []).append(m)
                print(f"{name} frac={frac}: rmse={m['rmse']:.4f} "
                      f"mae={m['mae']:.4f} r2={m['r2']:.4f} sec={dt:.1f}",
                      flush=True)
                if name not in best_fitted or m["rmse"] < best_fitted[name][1]:
                    best_fitted[name] = (fitted, m["rmse"])
                # Early stopping check vs previous stage of THIS model
                if name in prev_rmse:
                    rel = (prev_rmse[name] - m["rmse"]) / prev_rmse[name]
                    if rel < args.min_improvement:
                        stopped[name] = True
                        print(f"[early stop] {name}: rel improvement "
                              f"{rel:.4%} < {args.min_improvement:.2%}",
                              flush=True)
                prev_rmse[name] = m["rmse"]
            train_sample.unpersist()

        best_name = min(best_fitted, key=lambda n: best_fitted[n][1])
        best_path = os.path.join(args.models_dir, "best_model")
        best_fitted[best_name][0].write().overwrite().save(best_path)
        print(f"best overall: {best_name} rmse={best_fitted[best_name][1]:.4f} "
              f"saved to {best_path}", flush=True)

        metrics = {
            "stages": history,
            "best_model_name": best_name,
            "best_rmse": best_fitted[best_name][1],
            "stopped_early": stopped,
            "rule": f"stop when relative RMSE improvement < {args.min_improvement}",
            "fractions": fractions,
            "test_rows": int(test_rows),
            "test_sample_frac": args.test_sample_frac,
            "seed": args.seed,
            "target": TARGET,
        }
        out = os.path.join(args.reports_dir, "metrics_staged.json")
        with open(out, "w") as fh:
            json.dump(metrics, fh, indent=2)
        print(f"wrote {out}", flush=True)
        test_sample.unpersist()
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
