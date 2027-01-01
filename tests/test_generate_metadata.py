from __future__ import annotations

import importlib
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest


class _FakeColumn:
    def __init__(self, name: str):
        self.name = name
        self.ops: list[tuple[str, Any]] = []

    def cast(self, dtype: str) -> _FakeColumn:
        self.ops.append(("cast", dtype))
        return self

    def isNotNull(self) -> _FakeColumn:
        self.ops.append(("isNotNull", None))
        return self

    def __gt__(self, other: int) -> _FakeColumn:
        self.ops.append(("gt", other))
        return self

    def __ne__(self, other: object) -> _FakeColumn:  # type: ignore[override]
        self.ops.append(("ne", other))
        return self


class _FakeDataFrameWriter:
    def __init__(self, df: _FakeDataFrame):
        self.df = df
        self.options: dict[str, Any] = {}
        self.mode_value: str | None = None
        self.csv_path: str | None = None

    def option(self, key: str, value: Any) -> _FakeDataFrameWriter:
        self.options[key] = value
        return self

    def mode(self, mode_value: str) -> _FakeDataFrameWriter:
        self.mode_value = mode_value
        return self

    def csv(self, path: str) -> None:
        self.csv_path = path


class _FakeDataFrame:
    def __init__(self, load_path: str):
        self.load_path = load_path
        self.dropped: list[str] = []
        self.added_columns: list[tuple[str, _FakeColumn]] = []
        self.filters: list[_FakeColumn] = []
        self.repartition_num: int | None = None
        self.selected: tuple[str, ...] | None = None
        self.writer = _FakeDataFrameWriter(self)

    def drop(self, col_name: str) -> _FakeDataFrame:
        self.dropped.append(col_name)
        return self

    def withColumn(self, col_name: str, col_expr: _FakeColumn) -> _FakeDataFrame:
        self.added_columns.append((col_name, col_expr))
        return self

    def filter(self, cond: _FakeColumn) -> _FakeDataFrame:
        self.filters.append(cond)
        return self

    def repartition(self, num_partitions: int) -> _FakeDataFrame:
        self.repartition_num = num_partitions
        return self

    def select(self, *cols: str) -> _FakeDataFrame:
        self.selected = cols
        return self

    @property
    def write(self) -> _FakeDataFrameWriter:
        return self.writer


class _FakeReader:
    def __init__(self, fail_on_substring: str | None = None):
        self.format_name: str | None = None
        self.options: dict[str, str] = {}
        self.loaded_paths: list[str] = []
        self.frames: list[_FakeDataFrame] = []
        self.fail_on_substring = fail_on_substring

    def format(self, fmt: str) -> _FakeReader:
        self.format_name = fmt
        return self

    def option(self, key: str, value: str) -> _FakeReader:
        self.options[key] = value
        return self

    def load(self, path: str) -> _FakeDataFrame:
        self.loaded_paths.append(path)
        if self.fail_on_substring and self.fail_on_substring in path:
            raise RuntimeError(f"Simulated GCS read failure for {path}")
        frame = _FakeDataFrame(path)
        self.frames.append(frame)
        return frame


class _FakeSparkSession:
    def __init__(self, fail_on_substring: str | None = None):
        self.read = _FakeReader(fail_on_substring=fail_on_substring)


@pytest.fixture
def metadata_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import notebooks.generate_metadata with lightweight pyspark stubs."""
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo_root))

    pyspark_mod = types.ModuleType("pyspark")
    sql_mod = types.ModuleType("pyspark.sql")
    funcs_mod = types.ModuleType("pyspark.sql.functions")

    class _Builder:
        def __init__(self) -> None:
            self.created = False

        def appName(self, name: str) -> _Builder:
            return self

        def getOrCreate(self) -> _FakeSparkSession:
            self.created = True
            return _FakeSparkSession()

    class SparkSession:
        builder = _Builder()

    def regexp_extract(col_name: str, pattern: str, idx: int) -> _FakeColumn:
        col_obj = _FakeColumn(col_name)
        col_obj.ops.append(("regexp_extract", (pattern, idx)))
        return col_obj

    def col(col_name: str) -> _FakeColumn:
        return _FakeColumn(col_name)

    def when(condition: _FakeColumn, value: _FakeColumn) -> _FakeColumn:
        col_obj = _FakeColumn("when")
        col_obj.ops.append(("when", (condition, value)))
        return col_obj

    sql_mod.SparkSession = SparkSession  # type: ignore[attr-defined]
    funcs_mod.regexp_extract = regexp_extract  # type: ignore[attr-defined]
    funcs_mod.col = col  # type: ignore[attr-defined]
    funcs_mod.when = when  # type: ignore[attr-defined]
    pyspark_mod.sql = sql_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "pyspark", pyspark_mod)
    monkeypatch.setitem(sys.modules, "pyspark.sql", sql_mod)
    monkeypatch.setitem(sys.modules, "pyspark.sql.functions", funcs_mod)
    monkeypatch.delitem(sys.modules, "notebooks.generate_metadata", raising=False)

    return importlib.import_module("notebooks.generate_metadata")


def test_import_has_no_spark_side_effects(metadata_module: Any) -> None:
    pyspark_sql = sys.modules["pyspark.sql"]
    assert pyspark_sql.SparkSession.builder.created is False


def test_extract_split_metadata_pipeline(metadata_module: Any) -> None:
    spark = _FakeSparkSession()
    out = metadata_module.extract_split_metadata(
        spark=spark,
        bucket="gs://bucket/root/",
        version="dr_unified_v2",
        split="train",
        min_file_size=10_000,
    )

    assert out == "gs://bucket/root/etl_metadata/dr_unified_v2_train_metadata.csv"
    assert spark.read.format_name == "binaryFile"
    assert spark.read.options == {
        "recursiveFileLookup": "true",
        "pathGlobFilter": "*.jpg",
    }
    assert spark.read.loaded_paths == ["gs://bucket/root/dr_unified_v2/train/*"]

    frame = spark.read.frames[0]
    assert frame.dropped == ["content"]
    assert len(frame.added_columns) == 1
    col_name, col_expr = frame.added_columns[0]
    assert col_name == "class"
    # Must guard empty string from regexp_extract before casting to int (ANSI-safe)
    assert len(col_expr.ops) == 1
    op_name, (cond_col, value_col) = col_expr.ops[0]
    assert op_name == "when"
    assert ("regexp_extract", (r"/dr_unified_v2/train/(\d)/", 1)) in cond_col.ops
    assert ("ne", "") in cond_col.ops
    assert ("cast", "int") in value_col.ops

    # Evaluate extracted pattern and guarded cast against realistic paths
    pattern = dict(cond_col.ops)["regexp_extract"][0]
    sample_paths = [
        ("gs://bucket/root/dr_unified_v2/train/0/img0.jpg", 0),
        ("gs://bucket/root/dr_unified_v2/train/4/sub/img4.jpg", 4),
        ("gs://bucket/train/9/dr_unified_v2/train/2/img2.jpg", 2),
        ("gs://bucket/root/dr_unified_v2/train/10/bad.jpg", None),
        ("gs://bucket/root/dr_unified_v2/val/2/wrong_split.jpg", None),
        ("gs://bucket/root/other_version/train/3/wrong_version.jpg", None),
    ]
    for sample_path, expected in sample_paths:
        match = re.search(pattern, sample_path)
        raw = match.group(1) if match else ""
        # Empty string must never be passed to int()
        parsed = int(raw) if raw != "" else None
        assert parsed == expected

    # Must filter both unmatched (NULL) class labels and small files
    assert len(frame.filters) == 2
    assert frame.filters[0].name == "class"
    assert ("isNotNull", None) in frame.filters[0].ops
    assert frame.filters[1].name == "length"
    assert ("gt", 10_000) in frame.filters[1].ops

    assert frame.repartition_num == 10
    assert frame.selected == ("path", "class", "length", "modificationTime")
    assert frame.writer.options == {"header": True}
    assert frame.writer.mode_value == "overwrite"
    assert frame.writer.csv_path == out


@pytest.mark.parametrize(
    ("bucket", "version", "split", "min_size"),
    [
        ("", "v1", "train", 10),
        ("   ", "v1", "train", 10),
        ("///", "v1", "train", 10),
        ("gs://", "v1", "train", 10),
        ("gs:///", "v1", "train", 10),
        ("://bucket", "v1", "train", 10),
        ("gs ://bucket", "v1", "train", 10),
        ("123://bucket", "v1", "train", 10),
        ("gs://bucket\x00evil", "v1", "train", 10),
        ("gs:///bucket", "v1", "train", 10),
        ("GS:///bucket", "v1", "train", 10),
        ("s3:///bucket", "v1", "train", 10),
        ("gs:// /root", "v1", "train", 10),
        ("gs://bucket/root  /", "v1", "train", 10),
        ("gs://bucket\nroot", "v1", "train", 10),
        ("gs://bucket\troot", "v1", "train", 10),
        ("gs://bucket/root\r", "v1", "train", 10),
        ("gs://bucket/root\x7f", "v1", "train", 10),
        ("gs://bucket/root*", "v1", "train", 10),
        ("gs://bucket/root?", "v1", "train", 10),
        ("gs://bucket/[ab]", "v1", "train", 10),
        ("gs://bucket/{a,b}", "v1", "train", 10),
        ("gs://bucket/root#frag", "v1", "train", 10),
        ("gs://my bucket/root", "v1", "train", 10),
        ("s3://my bucket/root", "v1", "train", 10),
        ("gs://b", "etl_metadata", "train", 10),
        (None, "v1", "train", 10),
        ("gs://b", "", "train", 10),
        ("gs://b", "   ", "train", 10),
        ("gs://b", " v1", "train", 10),
        ("gs://b", "v1 ", "train", 10),
        ("gs://b", "v1/", "train", 10),
        ("gs://b", "a/b", "train", 10),
        ("gs://b", "..", "train", 10),
        ("gs://b", "v1\\sub", "train", 10),
        ("gs://b", "v*", "train", 10),
        ("gs://b", "v?", "train", 10),
        ("gs://b", "v[1]", "train", 10),
        ("gs://b", "{v1,v2}", "train", 10),
        ("gs://b", "v1\n2", "train", 10),
        ("gs://b", "v1\t2", "train", 10),
        ("gs://b", "v1\x7f", "train", 10),
        ("gs://b", "v1", "", 10),
        ("gs://b", "v1", "   ", 10),
        ("gs://b", "v1", " train ", 10),
        ("gs://b", "v1", "train/", 10),
        ("gs://b", "v1", "../val", 10),
        ("gs://b", "v1", ".", 10),
        ("gs://b", "v1", "train\x00", 10),
        ("gs://b", "v1", "train", -1),
        ("gs://b", "v1", "train", True),
        ("gs://b", "v1", "train", False),
        ("gs://b", "v1", "train", 10.5),
        ("gs://b", "v1", "train", "10"),
    ],
)
def test_extract_split_metadata_validates_inputs(
    metadata_module: Any,
    bucket: Any,
    version: Any,
    split: Any,
    min_size: Any,
) -> None:
    spark = _FakeSparkSession()
    with pytest.raises(ValueError):
        metadata_module.extract_split_metadata(
            spark=spark,
            bucket=bucket,
            version=version,
            split=split,
            min_file_size=min_size,
        )


def test_extract_split_metadata_trims_bucket_and_escapes_version(
    metadata_module: Any,
) -> None:
    spark = _FakeSparkSession()
    out = metadata_module.extract_split_metadata(
        spark=spark,
        bucket="  gs://bucket/root/ ",
        version="v1.0",
        split="train",
    )

    assert out == "gs://bucket/root/etl_metadata/v1.0_train_metadata.csv"
    assert spark.read.loaded_paths == ["gs://bucket/root/v1.0/train/*"]
    frame = spark.read.frames[0]
    _, col_expr = frame.added_columns[0]
    _, (cond_col, _) = col_expr.ops[0]
    pattern = dict(cond_col.ops)["regexp_extract"][0]
    assert pattern == r"/v1\.0/train/(\d)/"
    assert re.search(pattern, "gs://bucket/root/v1.0/train/3/img.jpg") is not None
    assert re.search(pattern, "gs://bucket/root/v1X0/train/3/img.jpg") is None


def test_run_etl_fails_fast_on_invalid_config(metadata_module: Any) -> None:
    spark = _FakeSparkSession()
    pyspark_sql = sys.modules["pyspark.sql"]
    with pytest.raises(ValueError, match="bucket"):
        metadata_module.run_etl(spark=spark, bucket="gs://")
    with pytest.raises(ValueError, match="min_file_size"):
        metadata_module.run_etl(spark=spark, min_file_size=-5)
    with pytest.raises(ValueError, match="min_file_size"):
        metadata_module.run_etl(spark=spark, min_file_size=True)
    with pytest.raises(ValueError, match="versions"):
        metadata_module.run_etl(spark=spark, versions="dr_unified_v2")
    with pytest.raises(ValueError, match="versions"):
        metadata_module.run_etl(spark=spark, versions=None)
    with pytest.raises(ValueError, match="splits"):
        metadata_module.run_etl(spark=spark, splits="train")
    with pytest.raises(ValueError, match="splits"):
        metadata_module.run_etl(spark=spark, splits={"train"})
    with pytest.raises(ValueError, match="version"):
        metadata_module.run_etl(spark=None, versions=["v1", "../escape"])
    with pytest.raises(ValueError, match="split"):
        metadata_module.run_etl(spark=None, splits=["train", "bad/split"])
    assert spark.read.loaded_paths == []
    assert pyspark_sql.SparkSession.builder.created is False


def test_extract_split_metadata_allows_file_uri(metadata_module: Any) -> None:
    spark = _FakeSparkSession()
    out = metadata_module.extract_split_metadata(
        spark=spark,
        bucket="file:///tmp/retino/",
        version="dr_unified_v2",
        split="val",
    )
    assert out == "file:///tmp/retino/etl_metadata/dr_unified_v2_val_metadata.csv"
    assert spark.read.loaded_paths == ["file:///tmp/retino/dr_unified_v2/val/*"]


def test_run_etl_rejects_colliding_output_paths(metadata_module: Any) -> None:
    spark = _FakeSparkSession()
    pyspark_sql = sys.modules["pyspark.sql"]
    with pytest.raises(ValueError, match="collision"):
        metadata_module.run_etl(
            spark=None,
            versions=["v1", "v1"],
            splits=["train"],
        )
    with pytest.raises(ValueError, match="collision"):
        metadata_module.run_etl(
            spark=spark,
            versions=["v1"],
            splits=["train", "train"],
        )
    with pytest.raises(ValueError, match="collision"):
        metadata_module.run_etl(
            spark=None,
            versions=["a_b", "a"],
            splits=["c", "b_c"],
        )
    assert spark.read.loaded_paths == []
    assert pyspark_sql.SparkSession.builder.created is False


def test_run_etl_returns_empty_without_spark_when_no_work(
    metadata_module: Any,
) -> None:
    pyspark_sql = sys.modules["pyspark.sql"]
    assert metadata_module.run_etl(spark=None, versions=[]) == []
    assert metadata_module.run_etl(spark=None, splits=[]) == []
    assert pyspark_sql.SparkSession.builder.created is False


def test_run_etl_logs_error_to_stderr_and_continues(
    metadata_module: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    spark = _FakeSparkSession(fail_on_substring="/val/")
    outputs = metadata_module.run_etl(
        spark=spark,
        bucket="gs://bucket/root",
        versions=["v1"],
        splits=["train", "val", "test"],
    )

    captured = capsys.readouterr()
    assert "Error with gs://bucket/root/v1/val/*:" in captured.err
    assert "Simulated GCS read failure" in captured.err
    assert outputs == [
        "gs://bucket/root/etl_metadata/v1_train_metadata.csv",
        "gs://bucket/root/etl_metadata/v1_test_metadata.csv",
    ]


def test_run_etl_rejects_output_dir_as_version(metadata_module: Any) -> None:
    pyspark_sql = sys.modules["pyspark.sql"]
    with pytest.raises(ValueError, match="etl_metadata"):
        metadata_module.run_etl(spark=None, versions=["etl_metadata"], splits=["train"])
    assert pyspark_sql.SparkSession.builder.created is False


def test_extract_split_metadata_allows_spaces_in_local_path(
    metadata_module: Any,
) -> None:
    spark = _FakeSparkSession()
    out = metadata_module.extract_split_metadata(
        spark=spark,
        bucket="file:///tmp/my retino/",
        version="v1",
        split="train",
    )
    assert out == "file:///tmp/my retino/etl_metadata/v1_train_metadata.csv"
    assert spark.read.loaded_paths == ["file:///tmp/my retino/v1/train/*"]
