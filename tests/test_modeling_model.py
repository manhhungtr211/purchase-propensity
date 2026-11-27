"""Tests for model training, prediction and evaluation metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from propensity.modeling.config import EvalConfig, ModelConfig, ModelingConfigError
from propensity.modeling.model import (
    ModelError,
    evaluate,
    evaluate_by_cutoff,
    fit_model,
    predict_proba,
)

Y = [0, 0, 1, 1]
P = [0.1, 0.4, 0.35, 0.8]


def frame(y: list[int], cutoffs: list[int] | None = None) -> pd.DataFrame:
    data = {"target": y}
    if cutoffs is not None:
        data["cutoff_day"] = cutoffs
    return pd.DataFrame(data)


def test_evaluate_known_values() -> None:
    result = evaluate(frame(Y), P, EvalConfig(top_fraction=0.25, n_calibration_bins=2))
    m = result.metrics
    assert m["n_rows"] == 4
    assert m["positive_rate"] == pytest.approx(0.5)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["pr_auc"] == pytest.approx(5 / 6)
    assert m["brier"] == pytest.approx(0.158125)
    y = np.array(Y)
    p = np.array(P)
    expected_ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert m["log_loss"] == pytest.approx(expected_ll)
    assert m["lift_top"] == pytest.approx(2.0)


def test_calibration_table() -> None:
    cal = evaluate(frame(Y), P, EvalConfig(n_calibration_bins=2)).calibration
    assert list(cal["bin"]) == [1, 2]
    assert list(cal["n"]) == [2, 2]
    assert list(cal["mean_pred"]) == pytest.approx([0.225, 0.6])
    assert list(cal["observed_rate"]) == pytest.approx([0.5, 0.5])


def test_roc_auc_handles_ties() -> None:
    m = evaluate(frame([0, 1, 0, 1]), [0.5, 0.5, 0.5, 0.5]).metrics
    assert m["roc_auc"] == pytest.approx(0.5)


def test_single_class_gives_nan_ranking_metrics() -> None:
    m = evaluate(frame([0, 0, 0]), [0.1, 0.2, 0.3]).metrics
    assert math.isnan(m["roc_auc"]) and math.isnan(m["pr_auc"]) and math.isnan(m["lift_top"])
    assert m["brier"] == pytest.approx(np.mean(np.square([0.1, 0.2, 0.3])))


def test_evaluate_by_cutoff() -> None:
    df = frame(Y + [1, 1], cutoffs=[140, 140, 140, 140, 147, 147])
    out = evaluate_by_cutoff(df, P + [0.6, 0.7])
    assert list(out["cutoff_day"]) == [140, 147]
    assert out.loc[0, "roc_auc"] == pytest.approx(0.75)
    assert math.isnan(out.loc[1, "roc_auc"])  # single class at cutoff 147
    assert list(out["n_rows"]) == [4, 2]


def test_evaluate_input_errors() -> None:
    with pytest.raises(ModelError):
        evaluate(frame(Y), [0.1, 0.2, 0.3])  # wrong length
    with pytest.raises(ModelError):
        evaluate(frame(Y), [0.1, 0.4, 0.35, 1.2])  # outside [0, 1]
    with pytest.raises(ModelError):
        evaluate(frame(Y), [0.1, 0.4, 0.35, np.nan])
    with pytest.raises(ModelError):
        evaluate(frame([0, 1, 2, 1]), P)
    with pytest.raises(ModelError):
        evaluate(pd.DataFrame({"x": [1]}), [0.5])
    with pytest.raises(ModelError):
        evaluate_by_cutoff(frame(Y), P)  # no cutoff column


def test_config_validation() -> None:
    with pytest.raises(ModelingConfigError):
        ModelConfig(learning_rate=0.0)
    with pytest.raises(ModelingConfigError):
        ModelConfig(subsample=1.5)
    with pytest.raises(ModelingConfigError):
        EvalConfig(top_fraction=0.0)
    with pytest.raises(ModelingConfigError):
        EvalConfig(n_calibration_bins=1)


def make_split(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    target = (x1 + 0.5 * rng.normal(size=n) > 0).astype(int)
    return pd.DataFrame(
        {
            "household_key": np.arange(n),
            "cutoff_day": 140,
            "x1": x1,
            "x2": x2,
            "target": target,
            "split": "train",
        }
    )


def test_fit_model_predicts_and_is_reproducible() -> None:
    pytest.importorskip("lightgbm")
    train, val = make_split(600, 0), make_split(300, 1)
    cfg = ModelConfig(n_estimators=100, early_stopping_rounds=10, min_child_samples=5)

    model = fit_model(train, val, cfg)
    again = fit_model(train, val, cfg)
    proba = predict_proba(model, val)

    assert model.feature_columns == ("x1", "x2")
    assert 1 <= model.best_iteration <= 100
    assert proba.index.equals(val.index)
    assert proba.between(0, 1).all()
    assert evaluate(val, proba).metrics["roc_auc"] > 0.8
    pd.testing.assert_series_equal(proba, predict_proba(again, val))


def test_fit_and_predict_errors() -> None:
    pytest.importorskip("lightgbm")
    train, val = make_split(200, 0), make_split(100, 1)
    with pytest.raises(ModelError):
        fit_model(train.assign(target=0), val)
    model = fit_model(train, val, ModelConfig(n_estimators=20, min_child_samples=5))
    with pytest.raises(ModelError):
        predict_proba(model, val.drop(columns="x2"))


def test_precision_at_k_and_gains_table() -> None:
    # top 25% of 4 rows = best score 0.8 (y=1): precision 1, lift 2
    result = evaluate(frame(Y), P, EvalConfig(top_fraction=0.25, n_gains_bins=2))
    assert result.metrics["precision_top"] == pytest.approx(1.0)
    assert result.metrics["lift_top"] == pytest.approx(2.0)

    g = result.gains
    assert list(g["group"]) == [1, 2]
    assert list(g["n"]) == [2, 2]
    # scores sorted: 0.8(y1), 0.4(y0) | 0.35(y1), 0.1(y0)
    assert list(g["n_pos"]) == [1, 1]
    assert list(g["gain"]) == pytest.approx([0.5, 1.0])
    assert list(g["precision_at_k"]) == pytest.approx([0.5, 0.5])
    assert list(g["lift_at_k"]) == pytest.approx([1.0, 1.0])
    assert list(g["cum_pop_share"]) == pytest.approx([0.5, 1.0])


def test_gains_nan_when_no_positives_and_bins_capped() -> None:
    g = evaluate(frame([0, 0, 0]), [0.1, 0.2, 0.3], EvalConfig(n_gains_bins=10)).gains
    assert len(g) == 3  # never more groups than rows
    assert g["gain"].isna().all() and g["lift_at_k"].isna().all()
    with pytest.raises(ModelingConfigError):
        EvalConfig(n_gains_bins=1)
