from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from typing import Any

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, regexp_extract, when

# Define GCS base path
BUCKET = "gs://retinopathy_dataset_bucket/RetinopathyDataset"
VERSIONS = ["augmented_resized_V2", "dr_unified_v2"]
SPLITS = ["train", "val", "test"]
MIN_FILE_SIZE_BYTES = 10_000


def _normalize_bucket(bucket: str) -> str:
    """Validate and normalize a bucket URI or base directory path."""
    if not isinstance(bucket, str) or not bucket.strip():
        raise ValueError("bucket must be a non-empty string")
    if "://" in bucket:
        scheme, _, rest = bucket.partition("://")
        if not scheme.strip() or not rest.strip("/ "):
            raise ValueError(f"bucket must contain a valid URI, got {bucket!r}")
    base = bucket.rstrip("/")
    if not base.strip():
        raise ValueError(f"bucket must be a non-empty string, got {bucket!r}")
    return base


def _validate_path_segment(value: str, name: str) -> None:
    """Ensure a dataset version or split is a single safe path segment."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if value in {".", ".."} or "/" in value or "\\" in value or "\x00" in value:
        raise ValueError(
            f"{name} must be a single path segment without separators, got {value!r}"
        )


def _validate_min_file_size(min_file_size: int) -> None:
    """Ensure min_file_size is a non-negative integer (rejecting bools)."""
    if (
        isinstance(min_file_size, bool)
        or not isinstance(min_file_size, int)
        or min_file_size < 0
    ):
        raise ValueError(
            f"min_file_size must be a non-negative integer, got {min_file_size!r}"
        )


def extract_split_metadata(
    spark: Any,
    bucket: str,
    version: str,
    split: str,
    min_file_size: int = MIN_FILE_SIZE_BYTES,
) -> str:
    """Extract and write image metadata CSV for a single dataset version and split."""
    base = _normalize_bucket(bucket)
    _validate_path_segment(version, "version")
    _validate_path_segment(split, "split")
    _validate_min_file_size(min_file_size)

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

    # Extract class label from path using regex; guard empty string before
    # casting so Spark ANSI mode (default in Spark 4.0+) does not fail on
    # non-matching paths
    raw_class = regexp_extract("path", class_pattern, 1)
    df = df.withColumn(
        "class", when(raw_class != "", raw_class.cast("int"))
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
    base = _normalize_bucket(bucket)
    _validate_min_file_size(min_file_size)
    if isinstance(versions, (str, bytes)):
        raise ValueError("versions must be a sequence of strings, not a bare string")
    if isinstance(splits, (str, bytes)):
        raise ValueError("splits must be a sequence of strings, not a bare string")

    if spark is None:
        spark = SparkSession.builder.appName("ImageMetadataETL").getOrCreate()

    outputs: list[str] = []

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
