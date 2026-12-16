from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from typing import Any

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, regexp_extract

# Define GCS base path
BUCKET = "gs://retinopathy_dataset_bucket/RetinopathyDataset"
VERSIONS = ["augmented_resized_V2", "dr_unified_v2"]
SPLITS = ["train", "val", "test"]
MIN_FILE_SIZE_BYTES = 10_000


def extract_split_metadata(
    spark: Any,
    bucket: str,
    version: str,
    split: str,
    min_file_size: int = MIN_FILE_SIZE_BYTES,
) -> str:
    """Extract and write image metadata CSV for a single dataset version and split."""
    if not bucket or not version or not split:
        raise ValueError("bucket, version, and split must be non-empty strings")
    if min_file_size < 0:
        raise ValueError(f"min_file_size must be non-negative, got {min_file_size}")

    base = bucket.rstrip("/")
    input_path = f"{base}/{version}/{split}/*"
    output_path = f"{base}/etl_metadata/{version}_{split}_metadata.csv"
    class_pattern = rf"/{re.escape(split)}/(\d)/"

    print(f"Starting: {version}/{split}")

    # Load image files using Spark's binaryFile format
    df = (
        spark.read.format("binaryFile")
        .option("recursiveFileLookup", "true")
        .option("pathGlobFilter", "*.jpg")
        .load(input_path)
    )

    # Drop raw image binary content
    df = df.drop("content")

    # Extract class label from path using regex and drop unmatched rows
    df = df.withColumn(
        "class", regexp_extract("path", class_pattern, 1).cast("int")
    )
    df = df.filter(col("class").isNotNull())

    # Filter out small/corrupt files
    df = df.filter(col("length") > min_file_size)

    # Repartition to optimize parallel writing
    df = df.repartition(10)

    # Save metadata as CSV to GCS
    (
        df.select("path", "class", "length", "modificationTime")
        .write.option("header", True)
        .mode("overwrite")
        .csv(output_path)
    )

    print(f"Success: {output_path}")
    return output_path


def run_etl(
    spark: Any | None = None,
    bucket: str = BUCKET,
    versions: Sequence[str] = VERSIONS,
    splits: Sequence[str] = SPLITS,
    min_file_size: int = MIN_FILE_SIZE_BYTES,
) -> list[str]:
    """Run metadata extraction across all configured dataset versions and splits."""
    if spark is None:
        spark = SparkSession.builder.appName("ImageMetadataETL").getOrCreate()

    outputs: list[str] = []
    base = bucket.rstrip("/")

    # Loop through all dataset versions and splits
    for version in versions:
        for split in splits:
            input_path = f"{base}/{version}/{split}/*"
            try:
                output_path = extract_split_metadata(
                    spark=spark,
                    bucket=base,
                    version=version,
                    split=split,
                    min_file_size=min_file_size,
                )
                outputs.append(output_path)
            except Exception as e:
                print(f"Error with {input_path}: {e}", file=sys.stderr)

    return outputs


if __name__ == "__main__":
    run_etl()
