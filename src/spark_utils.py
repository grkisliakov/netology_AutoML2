"""Shared SparkSession factory for the NYC TLC fare_amount pipeline."""
from pyspark.sql import SparkSession


def get_spark(app_name: str = "nyc-tlc-fare") -> SparkSession:
    """Return a local[*] SparkSession configured for the single-node pipeline."""
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
