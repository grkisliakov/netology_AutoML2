"""Shared SparkSession factory for the NYC TLC fare_amount pipeline."""
from pyspark.sql import SparkSession


def get_spark(
    app_name: str = "nyc-tlc-fare",
    driver_memory: str = "4g",
    shuffle_partitions: str = "16",
) -> SparkSession:
    """Return a local[*] SparkSession configured for the single-node pipeline."""
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", shuffle_partitions)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
