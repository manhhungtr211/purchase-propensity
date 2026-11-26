"""Tests for feature/label assembly and temporal split."""

from __future__ import annotations

import pandas as pd
import pytest

from propensity.modeling.config import ModelingConfigError, SplitConfig
from propensity.modeling.dataset import (
    DatasetError,
    build_training_frame,
    split_by_cutoff,
    summarize_splits,
)
from propensity.time_config import TimeConfig

TIME = TimeConfig(
    prediction_window_days=7,
    first_cutoff_day=14,
    last_cutoff_day=56,
    cutoff_step_days=7,
)  # cutoffs: 14, 21, 28, 35, 42, 49, 56
CFG = SplitConfig(train_end_cutoff=28, val_end_cutoff=42, time=TIME)
CUTOFFS = TIME.cutoffs


def make_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = [(h, c) for c in CUTOFFS for h in (1, 2)]
    features = pd.DataFrame(keys, columns=["household_key", "cutoff_day"])
    features["F_c"] = 1.0
    labels = features[["household_key", "cutoff_day"]].copy()
    labels["target"] = [(h + c // 7) % 2 for h, c in keys]
    return features, labels


def test_build_training_frame_joins_and_sorts() -> None:
    features, labels = make_panels()
    frame = build_training_frame(features.sample(frac=1, random_state=0), labels, CFG)
    assert len(frame) == len(features)
    assert list(frame.columns) == ["household_key", "cutoff_day", "F_c", "target"]
    assert frame["target"].dtype == "int64"
    sorted_keys = frame.sort_values(["household_key", "cutoff_day"], ignore_index=True)
    assert frame[["household_key", "cutoff_day"]].equals(
        sorted_keys[["household_key", "cutoff_day"]]
    )


def test_build_training_frame_key_mismatch_raises() -> None:
    features, labels = make_panels()
    with pytest.raises(DatasetError):
        build_training_frame(features.iloc[:-1], labels, CFG)
    with pytest.raises(DatasetError):
        build_training_frame(features, labels.iloc[:-1], CFG)


def test_build_training_frame_duplicate_and_bad_target_raise() -> None:
    features, labels = make_panels()
    with pytest.raises(DatasetError):
        build_training_frame(pd.concat([features, features.iloc[[0]]]), labels, CFG)
    bad = labels.copy()
    bad.loc[0, "target"] = 2
    with pytest.raises(DatasetError):
        build_training_frame(features, bad, CFG)
    with pytest.raises(DatasetError):
        build_training_frame(features.assign(target=1), labels, CFG)
    with pytest.raises(DatasetError):
        build_training_frame(features.drop(columns="cutoff_day"), labels, CFG)


def test_split_by_cutoff_assigns_whole_cutoffs() -> None:
    features, labels = make_panels()
    frame = build_training_frame(features, labels, CFG)
    train, val, test = split_by_cutoff(frame, CFG)
    assert set(train["cutoff_day"]) == {14, 21, 28}
    assert set(val["cutoff_day"]) == {35, 42}
    assert set(test["cutoff_day"]) == {49, 56}
    assert set(train["split"]) == {"train"}
    assert len(train) + len(val) + len(test) == len(frame)
    assert not set(train["cutoff_day"]) & set(val["cutoff_day"])


def test_split_overlapping_label_windows_raise() -> None:
    frame = pd.DataFrame(
        {
            "household_key": [1, 1, 1, 1],
            "cutoff_day": [14, 28, 30, 56],  # train ends 28, val starts 30 (< 28 + 7)
            "target": [0, 1, 0, 1],
        }
    )
    with pytest.raises(DatasetError):
        split_by_cutoff(frame, CFG)


def test_split_empty_part_raises() -> None:
    frame = pd.DataFrame(
        {"household_key": [1, 1], "cutoff_day": [14, 21], "target": [0, 1]}
    )
    with pytest.raises(DatasetError):
        split_by_cutoff(frame, CFG)


def test_summarize_splits() -> None:
    features, labels = make_panels()
    frame = build_training_frame(features, labels, CFG)
    train, val, test = split_by_cutoff(frame, CFG)
    summary = summarize_splits(pd.concat([train, val, test], ignore_index=True), CFG)
    assert list(summary["split"]) == ["train", "val", "test"]
    assert list(summary["n_rows"]) == [6, 4, 4]
    assert list(summary["n_households"]) == [2, 2, 2]
    assert summary.loc[0, "min_cutoff"] == 14 and summary.loc[0, "max_cutoff"] == 28
    assert summary["positive_rate"].between(0, 1).all()


def test_split_config_validation() -> None:
    with pytest.raises(ModelingConfigError):
        SplitConfig(train_end_cutoff=29, val_end_cutoff=42, time=TIME)  # off grid
    with pytest.raises(ModelingConfigError):
        SplitConfig(train_end_cutoff=42, val_end_cutoff=28, time=TIME)  # wrong order
    with pytest.raises(ModelingConfigError):
        SplitConfig(household_col="target")  # duplicate column names
    wide = TimeConfig(
        prediction_window_days=14,
        first_cutoff_day=14,
        last_cutoff_day=56,
        cutoff_step_days=7,
    )
    with pytest.raises(ModelingConfigError):
        SplitConfig(train_end_cutoff=28, val_end_cutoff=42, time=wide)  # label overlap


def test_default_split_config_is_valid() -> None:
    cfg = SplitConfig()
    assert cfg.train_end_cutoff == 532 and cfg.val_end_cutoff == 616
