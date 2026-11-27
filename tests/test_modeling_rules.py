"""Tests for the recency / frequency / R x F rule baselines."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from test_modeling_pipeline import make_tables

from propensity.modeling.config import ModelingConfigError, PipelineConfig
from propensity.modeling.rules import (
    RuleConfig,
    RuleError,
    fit_rule,
    predict_rule,
    run_rule_baselines,
    save_rule_result,
)

EDGES = (7.0, 14.0)  # recency bands: <=7, (7,14], >14


def toy_train() -> pd.DataFrame:
    # recency 3 -> 4/4 positive, 10 -> 2/4, 30 -> 0/4; F high for even rows
    return pd.DataFrame(
        {
            "recency_c": [3] * 4 + [10] * 4 + [30] * 4,
            "F_c": [1.0, 2.0] * 6,
            "target": [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        }
    )


def test_recency_rule_uses_group_rate() -> None:
    cfg = RuleConfig(kind="r", recency_edges=EDGES, min_cell_rows=1)
    rule = fit_rule(toy_train(), cfg)
    new = pd.DataFrame({"recency_c": [1, 7, 8, 14, 15, 400]}, index=[10, 11, 12, 13, 14, 15])
    prob = predict_rule(rule, new)
    assert list(prob.index) == list(new.index)
    assert prob.tolist() == pytest.approx([1.0, 1.0, 0.5, 0.5, 0.0, 0.0])


def test_frequency_rule_groups_by_train_quantiles() -> None:
    cfg = RuleConfig(kind="f", n_frequency_bins=2, min_cell_rows=1)
    rule = fit_rule(toy_train(), cfg)
    assert len(rule.frequency_edges) == 1
    prob = predict_rule(rule, pd.DataFrame({"F_c": [1.0, 2.0]}))
    assert prob.between(0, 1).all()
    assert prob.iloc[0] == pytest.approx(
        toy_train().loc[toy_train()["F_c"] <= rule.frequency_edges[0], "target"].mean()
    )


def test_rxf_cell_and_fallbacks() -> None:
    train = toy_train()
    cfg = RuleConfig(kind="rxf", recency_edges=EDGES, n_frequency_bins=2, min_cell_rows=2)
    rule = fit_rule(train, cfg)
    cell = predict_rule(rule, pd.DataFrame({"recency_c": [3, 30], "F_c": [1.0, 2.0]}))
    assert cell.tolist() == pytest.approx([1.0, 0.0])

    sparse = RuleConfig(kind="rxf", recency_edges=EDGES, n_frequency_bins=2, min_cell_rows=3)
    rule = fit_rule(train, sparse)  # every R x F cell has 2 rows -> falls back to the R band
    fb = predict_rule(rule, pd.DataFrame({"recency_c": [10], "F_c": [1.0]}))
    assert fb.iloc[0] == pytest.approx(0.5)

    big = RuleConfig(kind="rxf", recency_edges=EDGES, min_cell_rows=100)
    rule = fit_rule(train, big)  # nothing reliable -> overall train rate
    overall = predict_rule(rule, pd.DataFrame({"recency_c": [3], "F_c": [1.0]}))
    assert overall.iloc[0] == pytest.approx(train["target"].mean())


def test_missing_values_form_their_own_group() -> None:
    train = toy_train()
    train.loc[0:1, "recency_c"] = np.nan
    cfg = RuleConfig(kind="r", recency_edges=EDGES, min_cell_rows=1)
    rule = fit_rule(train, cfg)
    prob = predict_rule(rule, pd.DataFrame({"recency_c": [np.nan, 3.0]}))
    assert prob.iloc[0] == pytest.approx(1.0)  # the two NaN rows were both positive
    assert prob.iloc[1] == pytest.approx(1.0)


def test_input_validation() -> None:
    rule = fit_rule(toy_train(), RuleConfig(kind="r", recency_edges=EDGES))
    with pytest.raises(RuleError):
        predict_rule(rule, pd.DataFrame({"other": [1]}))
    with pytest.raises(RuleError):
        fit_rule(toy_train().assign(target=2), RuleConfig(kind="r"))
    with pytest.raises(RuleError):
        fit_rule(toy_train().drop(columns="target"), RuleConfig(kind="r"))
    with pytest.raises(ModelingConfigError):
        RuleConfig(kind="x")  # type: ignore[arg-type]
    with pytest.raises(ModelingConfigError):
        RuleConfig(recency_edges=(5.0, 5.0))
    with pytest.raises(ModelingConfigError):
        RuleConfig(recency_col="F_c")


@pytest.fixture(scope="module")
def rule_results():
    baskets, household_day = make_tables()
    return run_rule_baselines(baskets, household_day, config=PipelineConfig())


def test_pipeline_runs_all_rules_on_same_splits(rule_results) -> None:
    assert set(rule_results) == {"r", "f", "rxf"}
    sizes = {k: tuple(r.split_summary["n_rows"]) for k, r in rule_results.items()}
    assert len(set(sizes.values())) == 1
    for result in rule_results.values():
        assert list(result.metrics["split"]) == ["train", "val", "test"]
        assert {"roc_auc", "pr_auc", "log_loss", "brier", "precision_top", "lift_top"} <= set(
            result.metrics.columns
        )
        assert result.predictions["y_prob"].between(0, 1).all()
        assert {"gain", "precision_at_k", "lift_at_k"} <= set(result.gains.columns)
        assert set(result.gains["split"]) == {"train", "val", "test"}
        assert result.timings["pipeline_seconds"] > 0


def test_recency_rule_beats_chance_on_synthetic_data(rule_results) -> None:
    # synthetic households shop with a fixed daily propensity, so recent buyers return more often
    val = rule_results["r"].metrics.set_index("split").loc["val"]
    assert val["roc_auc"] > 0.55
    assert val["lift_top"] > 1.0


def test_save_rule_result(rule_results, tmp_path) -> None:
    paths = save_rule_result(rule_results["rxf"], tmp_path / "rxf")
    assert all(p.is_file() for p in paths.values())
    meta = json.loads(paths["rule"].read_text(encoding="utf-8"))
    assert meta["config"]["kind"] == "rxf"
    assert len(meta["rates"]) > 0
    assert len(pd.read_parquet(paths["predictions"])) == len(rule_results["rxf"].predictions)


def test_unknown_kind_rejected() -> None:
    baskets, household_day = make_tables(n_households=5)
    with pytest.raises(RuleError):
        run_rule_baselines(baskets, household_day, kinds=("r", "r"))
    with pytest.raises(RuleError):
        run_rule_baselines(baskets, household_day, kinds=("zzz",))  # type: ignore[arg-type]
