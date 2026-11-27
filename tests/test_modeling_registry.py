"""Tests for the file-based training-run registry."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from test_modeling_pipeline import SMALL_MODEL, make_tables

from propensity.modeling.config import ModelConfig, PipelineConfig
from propensity.modeling.pipeline import run_training_pipeline
from propensity.modeling.registry import (
    RegistryError,
    compare_runs,
    feature_diff,
    latest_version,
    list_versions,
    load_feature_sets,
    load_index,
    load_manifest,
    next_version,
    save_run,
    short_hash,
)

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")


@pytest.fixture(scope="module")
def tables():
    return make_tables()


@pytest.fixture(scope="module")
def result(tables):
    return run_training_pipeline(*tables, PipelineConfig(model=SMALL_MODEL))


def test_versions_increment_and_never_overwrite(result, tmp_path) -> None:
    root = tmp_path / "runs"
    assert next_version(root) == "v001"
    assert latest_version(root) is None
    v1, dir1 = save_run(result, root, "baseline")
    v2, dir2 = save_run(result, root, "same again")
    assert (v1, v2) == ("v001", "v002")
    assert dir1 != dir2 and dir1.is_dir() and dir2.is_dir()
    assert list_versions(root) == ["v001", "v002"]
    assert latest_version(root) == "v002"
    (root / "notes").mkdir()  # unrelated folders are ignored
    assert next_version(root) == "v003"


def test_note_is_required(result, tmp_path) -> None:
    with pytest.raises(RegistryError):
        save_run(result, tmp_path / "runs", "   ")
    with pytest.raises(RegistryError):
        save_run(result, tmp_path / "runs", "two\nlines")
    assert list_versions(tmp_path / "runs") == []


def test_manifest_content(result, tmp_path) -> None:
    version, run_dir = save_run(result, tmp_path / "runs", "baseline")
    manifest = load_manifest(tmp_path / "runs", version)
    assert manifest["note"] == "baseline"
    assert manifest["features"]["columns"] == list(result.model.feature_columns)
    assert manifest["features"]["n_features"] == len(result.model.feature_columns)
    assert manifest["train_config"]["config"]["model"]["n_estimators"] == 50
    assert manifest["train_config"]["config"]["split"]["train_end_cutoff"] == 532
    assert manifest["post_train"]["best_iteration"] == result.model.best_iteration
    assert manifest["post_train"]["model_type"] == "lightgbm"
    assert manifest["post_train"]["importance_type"] == "gain"
    importance = manifest["post_train"]["feature_importance"]
    assert set(importance) == set(result.model.feature_columns)
    assert list(importance.values()) == sorted(importance.values(), reverse=True)
    assert set(manifest["metrics"]) == {"train", "val", "test"}
    assert manifest["data"]["household_tables_used"] is False
    assert manifest["data"]["baskets_rows"] > 0
    assert "commit" in manifest["code"]["git"]
    for name in ("model.txt", "predictions.parquet", "metrics.csv", "manifest.json"):
        assert (run_dir / name).is_file()
    json.dumps(manifest)  # fully JSON serialisable


def test_index_has_one_row_per_run(result, tmp_path) -> None:
    root = tmp_path / "runs"
    save_run(result, root, "first")
    save_run(result, root, "second")
    index = load_index(root)
    assert list(index["version"]) == ["v001", "v002"]
    assert list(index["note"]) == ["first", "second"]
    assert {"val_roc_auc", "test_roc_auc", "learning_rate", "config_hash", "features_hash"} <= set(
        index.columns
    )
    assert index["config_hash"].nunique() == 1
    assert load_index(tmp_path / "missing").empty


def test_compare_runs_shows_only_differences(tables, result, tmp_path) -> None:
    root = tmp_path / "runs"
    save_run(result, root, "baseline")
    other = run_training_pipeline(
        *tables,
        PipelineConfig(model=replace(SMALL_MODEL, num_leaves=7, learning_rate=0.1)),
    )
    save_run(other, root, "smaller trees")

    table = compare_runs(root, ["v001", "v002"])
    assert table.loc["config.model.num_leaves"].tolist() == [31, 7]
    assert table.loc["config.model.learning_rate"].tolist() == [0.05, 0.1]
    assert "config.model.random_state" not in table.index  # unchanged -> hidden
    assert "n_features" not in table.index
    assert "val.roc_auc" in table.index and "test.log_loss" in table.index
    with pytest.raises(RegistryError):
        compare_runs(root, ["v001"])
    with pytest.raises(RegistryError):
        compare_runs(root, ["v001", "v099"])


def test_feature_diff_and_exclusions(tables, result, tmp_path) -> None:
    root = tmp_path / "runs"
    save_run(result, root, "all features")
    fewer = run_training_pipeline(
        *tables,
        PipelineConfig(
            model=SMALL_MODEL,
            preprocess=replace(
                PipelineConfig().preprocess,
                exclude_columns=(*PipelineConfig().preprocess.exclude_columns, "n_stores_c"),
            ),
        ),
    )
    save_run(fewer, root, "drop n_stores_c")
    diff = feature_diff(root, "v001", "v002")
    assert diff == {"added": [], "removed": ["n_stores_c"]}
    table = compare_runs(root, ["v001", "v002"])
    assert table.loc["n_features"].tolist() == [
        len(result.model.feature_columns),
        len(fewer.model.feature_columns),
    ]


def test_short_hash_is_stable_and_sensitive() -> None:
    assert short_hash(ModelConfig()) == short_hash(ModelConfig())
    assert short_hash(ModelConfig()) != short_hash(ModelConfig(num_leaves=15))
    assert len(short_hash([1, 2, 3])) == 8


def test_feature_sets_are_named_and_reused(tables, result, tmp_path) -> None:
    root = tmp_path / "runs"
    save_run(result, root, "baseline")
    save_run(result, root, "same features, run again")
    fewer = run_training_pipeline(
        *tables,
        PipelineConfig(
            model=SMALL_MODEL,
            preprocess=replace(
                PipelineConfig().preprocess,
                exclude_columns=(*PipelineConfig().preprocess.exclude_columns, "n_stores_c"),
            ),
        ),
    )
    save_run(fewer, root, "drop n_stores_c")
    save_run(result, root, "back to all features")

    index = load_index(root)
    assert list(index["feature_set"]) == ["FS_001", "FS_001", "FS_002", "FS_001"]
    sets = load_feature_sets(root)
    assert list(sets["feature_set"]) == ["FS_001", "FS_002"]
    assert list(sets["first_version"]) == ["v001", "v003"]
    assert sets.loc[1, "parent"] == "FS_001"
    assert load_manifest(root, "v003")["features"]["feature_set"] == "FS_002"
    table = compare_runs(root, ["v002", "v003"])
    assert table.loc["feature_set"].tolist() == ["FS_001", "FS_002"]


def test_training_time_is_recorded(result, tmp_path) -> None:
    assert set(result.timings) == {"pipeline_seconds"}
    assert result.timings["pipeline_seconds"] > 0

    version, _ = save_run(result, tmp_path / "runs", "timing")
    assert load_manifest(tmp_path / "runs", version)["timings"] == result.timings
    index = load_index(tmp_path / "runs")
    assert index.loc[0, "pipeline_seconds"] == result.timings["pipeline_seconds"]
