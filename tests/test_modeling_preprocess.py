"""Tests for select_model_columns and the placeholder preprocess functions."""

from __future__ import annotations

import pandas as pd
import pytest

from propensity.modeling.config import ModelingConfigError, PreprocessConfig
from propensity.modeling.preprocess import (
    PreprocessError,
    PreprocessParams,
    apply_preprocessor,
    fit_preprocessor,
    select_model_columns,
)


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "household_key": [1, 2],
            "cutoff_day": [140, 140],
            "recency_c": [3, 10],
            "F_c": [1.5, 0.4],
            "flag_no_ipt": pd.Series([0, 1], dtype="uint8"),
            "target": [1, 0],
            "split": ["train", "train"],
        }
    )


def test_select_model_columns_returns_x_and_y() -> None:
    x_train, y_train = select_model_columns(make_frame())
    assert list(x_train.columns) == ["recency_c", "F_c", "flag_no_ipt"]
    assert list(y_train) == [1, 0]
    assert y_train.dtype == "int64"
    assert y_train.index.equals(x_train.index)
    assert len(x_train) == 2


def test_select_model_columns_does_not_modify_input() -> None:
    frame = make_frame()
    x, y = select_model_columns(frame)
    x.loc[0, "recency_c"] = 999
    y.loc[0] = 0
    assert frame.loc[0, "recency_c"] == 3
    assert frame.loc[0, "target"] == 1
    assert "target" in frame.columns


def test_select_model_columns_explicit_list_keeps_given_order() -> None:
    cfg = PreprocessConfig(feature_columns=("F_c", "recency_c"))
    x, y = select_model_columns(make_frame(), cfg)
    assert list(x.columns) == ["F_c", "recency_c"]
    assert list(y) == [1, 0]


def test_select_model_columns_errors() -> None:
    with pytest.raises(PreprocessError):
        select_model_columns(make_frame().iloc[0:0])
    with pytest.raises(PreprocessError):
        select_model_columns(make_frame(), PreprocessConfig(feature_columns=("nope",)))
    with pytest.raises(PreprocessError):
        select_model_columns(make_frame().assign(dept="GROCERY"))
    only_keys = make_frame()[["household_key", "cutoff_day", "target", "split"]]
    with pytest.raises(PreprocessError):
        select_model_columns(only_keys)


def test_select_model_columns_target_errors() -> None:
    with pytest.raises(PreprocessError):
        select_model_columns(make_frame().drop(columns="target"))
    with pytest.raises(PreprocessError):
        select_model_columns(make_frame().assign(target=[1, 2]))
    with pytest.raises(PreprocessError):
        select_model_columns(make_frame().assign(target=[1, None]))


def test_preprocess_config_validation() -> None:
    with pytest.raises(ModelingConfigError):
        PreprocessConfig(feature_columns=())
    with pytest.raises(ModelingConfigError):
        PreprocessConfig(feature_columns=("F_c", "F_c"))
    with pytest.raises(ModelingConfigError):
        PreprocessConfig(feature_columns=("target",))
    with pytest.raises(ModelingConfigError):
        PreprocessConfig(target_col="")


def test_placeholders_raise_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        fit_preprocessor(make_frame())
    with pytest.raises(NotImplementedError):
        apply_preprocessor(make_frame(), PreprocessParams())


def test_select_model_columns_accepts_category() -> None:
    frame = make_frame().assign(
        hh_comp=pd.Categorical(["Single Male", None], categories=["Single Male", "Unknown"])
    )
    x, _ = select_model_columns(frame)
    assert isinstance(x["hh_comp"].dtype, pd.CategoricalDtype)
