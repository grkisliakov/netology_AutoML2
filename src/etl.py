"""ETL: raw NYC TLC yellow parquet -> silver (cleaned/enriched) -> gold (model-safe).

Steps
-----
1. Read every raw parquet file defensively (per-file read + unionByName with
   allowMissingColumns=True). Raw monthly files can differ in schema across
   months: a month may lack `Airport_fee`. Using an explicit StructType on
   read would fail when a month lacks that column, so instead we merge
   schemas by name, add `Airport_fee` as a null double if it is absent in all
   files, and then cast every expected column to its explicit type.
2. Apply data-quality filters + dropDuplicates on trip identity columns.
3. Derive pickup date/year/month/hour/dow, is_weekend, trip duration, avg speed.
4. Write silver Parquet (snappy), partitioned by pickup_year/pickup_month.
5. Write gold Parquet (snappy) with ONLY model-safe features + target +
   pickup_date, excluding leakage-post-outcome money/payment columns.
6. Demo silver.cache() + count + unpersist, print raw/silver/gold counts.
"""
import argparse
import glob
import os
import sys

from pyspark.sql import functions as F
from pyspark.sql.functions import col, lit, to_date, year, month, hour, dayofweek, unix_timestamp, when

from spark_utils import get_spark

# Explicit target schema after defensive merge.
EXPECTED_SCHEMA = [
    ("VendorID", "long"),
    ("tpep_pickup_datetime", "timestamp"),
    ("tpep_dropoff_datetime", "timestamp"),
    ("passenger_count", "double"),
    ("trip_distance", "double"),
    ("RatecodeID", "double"),
    ("store_and_fwd_flag", "string"),
    ("PULocationID", "long"),
    ("DOLocationID", "long"),
    ("payment_type", "long"),
    ("fare_amount", "double"),
    ("extra", "double"),
    ("mta_tax", "double"),
    ("tip_amount", "double"),
    ("tolls_amount", "double"),
    ("improvement_surcharge", "double"),
    ("total_amount", "double"),
    ("congestion_surcharge", "double"),
    ("Airport_fee", "double"),
]

REQUIRED_NON_NULL = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "PULocationID",
    "DOLocationID",
    "fare_amount",
]

DEDUP_SUBSET = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
]

# Target and gold feature columns. Money/payment columns are post-outcome and
# therefore excluded to prevent target leakage.
GOLD_NUMERIC = [
    "trip_distance",
    "passenger_count",
    "RatecodeID",
    "trip_duration_sec",
    "avg_speed_mph",
    "pickup_hour",
    "pickup_dow",
]
GOLD_CATEGORICAL = ["PULocationID", "DOLocationID", "VendorID"]


def read_raw(spark, raw_dir):
    paths = sorted(glob.glob(os.path.join(raw_dir, "**", "*.parquet"), recursive=True))
    if not paths:
        raise FileNotFoundError(f"no parquet files found under {raw_dir}")

    raw = None
    for p in paths:
        part = spark.read.parquet(p)
        raw = part if raw is None else raw.unionByName(part, allowMissingColumns=True)

    # Defensive schema handling: explicit StructType on read fails if a month
    # lacks Airport_fee; instead merge by name, add it as null double if absent.
    if "Airport_fee" not in raw.columns:
        raw = raw.withColumn("Airport_fee", lit(None).cast("double"))

    expected = {name for name, _ in EXPECTED_SCHEMA}
    missing = [c for c in expected if c not in raw.columns]
    if missing:
        raise ValueError(f"raw data missing expected columns: {sorted(missing)}")

    return raw.select([col(name).cast(dtype).alias(name) for name, dtype in EXPECTED_SCHEMA])


def transform(raw):
    dur = (
        unix_timestamp(col("tpep_dropoff_datetime"))
        - unix_timestamp(col("tpep_pickup_datetime"))
    )

    filtered = (
        raw.filter(col("trip_distance") > 0)
        # Domain caps: raw TLC contains absurd outliers (fare up to $335k,
        # distance up to 160k mi, pickup years 2002-2026). Legit NYC trips
        # are <150 mi / <$500; 2024 monthly files scope pickups to 2024.
        .filter(col("trip_distance") <= 150)
        .filter(col("fare_amount") > 0)
        .filter(col("fare_amount") <= 500)
        .filter(year(col("tpep_pickup_datetime")) == 2024)
        .filter(col("tpep_pickup_datetime") < col("tpep_dropoff_datetime"))
        .withColumn("trip_duration_sec", dur)
        .filter((col("trip_duration_sec") >= 60) & (col("trip_duration_sec") <= 21600))
        .filter(col("passenger_count").between(1, 6))
        .filter(col("PULocationID").between(1, 263))
        .filter(col("DOLocationID").between(1, 263))
        .filter(col("VendorID").isin(1, 2))
    )
    for c in REQUIRED_NON_NULL:
        filtered = filtered.filter(col(c).isNotNull())
    filtered = filtered.dropDuplicates(subset=DEDUP_SUBSET)

    silver = (
        filtered.withColumn("pickup_date", to_date(col("tpep_pickup_datetime")))
        .withColumn("pickup_year", year(col("pickup_date")))
        .withColumn("pickup_month", month(col("pickup_date")))
        .withColumn("pickup_hour", hour(col("tpep_pickup_datetime")))
        .withColumn("pickup_dow", dayofweek(col("tpep_pickup_datetime")))
        .withColumn("is_weekend", col("pickup_dow").isin(1, 7))
        .withColumn(
            "avg_speed_mph",
            when(
                col("trip_duration_sec") > 0,
                col("trip_distance") / (col("trip_duration_sec") / lit(3600.0)),
            ),
        )
        # Physical plausibility: avg speed above 150 mph is a data error.
        .filter(col("avg_speed_mph") <= 150)
    )
    return silver


def build_gold(silver):
    return silver.select(
        col("pickup_date"),
        col("pickup_year"),
        col("pickup_month"),
        col("fare_amount"),
        *[col(c) for c in GOLD_NUMERIC],
        *[col(c).cast("string").alias(c) for c in GOLD_CATEGORICAL],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="NYC TLC ETL raw -> silver -> gold")
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--silver", default="data/silver")
    parser.add_argument("--gold", default="data/gold")
    args = parser.parse_args()

    spark = get_spark("nyc-tlc-etl")
    spark.sparkContext.setLogLevel("WARN")
    try:
        raw = read_raw(spark, args.raw)
        raw_count = raw.count()

        silver = transform(raw)
        # Cache silver so the write below and the count demo reuse one pass.
        silver.cache()

        silver.write.mode("overwrite").option("compression", "snappy").partitionBy(
            "pickup_year", "pickup_month"
        ).parquet(args.silver)

        gold = build_gold(silver)
        gold.write.mode("overwrite").option("compression", "snappy").partitionBy(
            "pickup_year", "pickup_month"
        ).parquet(args.gold)

        # Cache demo: count silver while cached, then unpersist.
        silver_count = silver.count()
        gold_count = gold.count()
        silver.unpersist()

        print(f"raw rows:    {raw_count}")
        print(f"silver rows: {silver_count}")
        print(f"gold rows:   {gold_count}")

        # Data-quality gate on cached silver: fail loudly on garbage targets.
        from pyspark.sql.functions import max as spark_max, min as spark_min
        stats = silver.select(
            spark_min("fare_amount").alias("fare_min"),
            spark_max("fare_amount").alias("fare_max"),
            spark_min("trip_distance").alias("dist_min"),
            spark_max("trip_distance").alias("dist_max"),
        ).first()
        print(f"quality gate: fare in [{stats.fare_min}, {stats.fare_max}], "
              f"distance in [{stats.dist_min}, {stats.dist_max}]")
        assert stats.fare_min > 0 and stats.fare_max <= 500, "fare_amount out of bounds"
        assert stats.dist_min > 0 and stats.dist_max <= 150, "trip_distance out of bounds"
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
