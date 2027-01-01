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


_AUTHORITY_REQUIRED_SCHEMES = {"gs", "s3", "s3a", "s3n", "abfss", "wasbs"}
_GLOB_CHARS = set("*?[]{}")
_OUTPUT_DIR = "etl_metadata"


def _normalize_bucket(bucket: str) -> str:
    """Validate and normalize a bucket URI or base directory path."""
    if not isinstance(bucket, str) or not bucket.strip():
        raise ValueError("bucket must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in bucket):
        raise ValueError(
            f"bucket must not contain control characters, got {bucket!r}"
        )
    if any(ch in _GLOB_CHARS or ch == "#" for ch in bucket):
        raise ValueError(
            f"bucket must not contain glob wildcards or URI fragments, got {bucket!r}"
        )
    cleaned = bucket.strip()
    if "://" in cleaned:
        scheme, _, rest = cleaned.partition("://")
        if (
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", scheme)
            or not rest.strip("/ ")
        ):
            raise ValueError(f"bucket must contain a valid URI, got {bucket!r}")
        if scheme.lower() in _AUTHORITY_REQUIRED_SCHEMES:
            authority = rest.partition("/")[0]
            if not authority.strip() or any(ch.isspace() for ch in authority):
                raise ValueError(
                    f"bucket URI for {scheme}:// must include a valid bucket name, "
                    f"got {bucket!r}"
                )
    base = cleaned.rstrip("/")
    if not base.strip() or base != base.rstrip():
        raise ValueError(f"bucket must be a valid non-empty path, got {bucket!r}")
    return base


def _validate_path_segment(value: str, name: str) -> None:
    """Ensure a dataset version or split is a single safe path segment."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if (
        value != value.strip()
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
        or any(ch in _GLOB_CHARS for ch in value)
    ):
        raise ValueError(
            f"{name} must be a single path segment without separators, "
            f"glob wildcards, control characters, or outer whitespace, got {value!r}"
        )


def _validate_version(version: str) -> None:
    """Ensure a dataset version is safe and cannot overlap the ETL output folder."""
    _validate_path_segment(version, "version")
    if version == _OUTPUT_DIR:
        raise ValueError(
            f"version must not collide with output directory {_OUTPUT_DIR!r}"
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
    _validate_version(version)
    _validate_path_segment(split, "split")
    _validate_min_file_size(min_file_size)

    input_path = f"{base}/{version}/{split}/*"
    output_path = f"{base}/{_OUTPUT_DIR}/{version}_{split}_metadata.csv"
    class_pattern = rf"/{re.escape(version)}/{re.escape(split)}/(\d)/"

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
    if isinstance(versions, (str, bytes)) or not isinstance(versions, Sequence):
        raise ValueError("versions must be a sequence of strings")
    if isinstance(splits, (str, bytes)) or not isinstance(splits, Sequence):
        raise ValueError("splits must be a sequence of strings")

    validated_versions = list(versions)
    validated_splits = list(splits)
    for version in validated_versions:
        _validate_version(version)
    for split in validated_splits:
        _validate_path_segment(split, "split")

    if not validated_versions or not validated_splits:
        return []

    seen_outputs: dict[str, tuple[str, str]] = {}
    for version in validated_versions:
        for split in validated_splits:
            filename = f"{version}_{split}_metadata.csv"
            previous = seen_outputs.get(filename)
            if previous is not None:
                raise ValueError(
                    f"Output filename collision for {filename!r}: "
                    f"{previous!r} and {(version, split)!r}"
                )
            seen_outputs[filename] = (version, split)

    if spark is None:
        spark = SparkSession.builder.appName("ImageMetadataETL").getOrCreate()

    outputs: list[str] = []

    # Loop through all dataset versions and splits
    for version in validated_versions:
        for split in validated_splits:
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
