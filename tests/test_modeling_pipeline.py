"""Tests for the end-to-end training pipeline on synthetic loader-format tables."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from propensity.modeling.config import ModelConfig, ModelingConfigError, PipelineConfig
from propensity.modeling.config import EvalConfig, SplitConfig
from propensity.modeling.pipeline import run_training_pipeline, save_artifacts

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")


def make_tables(n_households: int = 40, max_day: int = 720, seed: int = 0):
    """Synthetic baskets_df / household_day_df shaped like the loader output."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    dept_rows: list[tuple] = []
    basket_id = 0
    for hh in range(1, n_households + 1):
        propensity = rng.uniform(0.03, 0.5)
        days = np.nonzero(rng.random(max_day) < propensity)[0] + 1
        for day in days:
            basket_id += 1
            spend = float(rng.uniform(2, 80))
            rows.append(
                {
                    "household_key": hh,
                    "BASKET_ID": basket_id,
                    "DAY": int(day),
                    "STORE_ID": int(rng.integers(1, 4)),
                    "basket_spend": spend,
                    "basket_items": int(rng.integers(1, 30)),
                    "n_departments": int(rng.integers(1, 5)),
                    "has_perishable": bool(rng.random() < 0.5),
                    "perishable_spend": spend * 0.3,
                    "private_spend": spend * 0.1,
                    "is_gas_only": False,
                    "used_coupon": bool(rng.random() < 0.1),
                    "coupon_discount": 0.0,
                }
            )
            dept_rows.append((hh, int(day), "GROCERY" if rng.random() < 0.7 else "PRODUCE"))
    baskets = pd.DataFrame(rows)
    days = (
        baskets[["household_key", "DAY"]]
        .drop_duplicates()
        .sort_values(["household_key", "DAY"], ignore_index=True)
    )
    days["inter_shopping_day_gap"] = days.groupby("household_key")["DAY"].diff().astype("float64")
    baskets = baskets.merge(days, on=["household_key", "DAY"])
    household_day = pd.DataFrame(dept_rows, columns=["household_key", "DAY", "DEPARTMENT"])
    return baskets, household_day.drop_duplicates()


SMALL_MODEL = ModelConfig(n_estimators=50, early_stopping_rounds=5, min_child_samples=20)


@pytest.fixture(scope="module")
def result():
    baskets, household_day = make_tables()
    return run_training_pipeline(baskets, household_day, PipelineConfig(model=SMALL_MODEL))


def test_pipeline_outputs(result) -> None:
    summary = result.split_summary
    assert list(summary["split"]) == ["train", "val", "test"]
    assert len(result.predictions) == int(summary["n_rows"].sum())
    assert set(result.predictions["split"]) == {"train", "val", "test"}
    assert result.predictions["y_prob"].between(0, 1).all()
    assert list(result.metrics["split"]) == ["train", "val", "test"]
    assert {"roc_auc", "pr_auc", "log_loss", "brier", "lift_top"} <= set(result.metrics.columns)
    assert result.metrics.loc[0, "roc_auc"] > 0.6  # fitted split should rank better than chance
    assert set(result.calibration["split"]) == {"train", "val", "test"}
    assert set(result.metrics_by_cutoff["split"]) == {"train", "val", "test"}
    assert result.params is None
    assert result.model.best_iteration >= 1


def test_pipeline_has_no_split_overlap(result) -> None:
    cutoffs = result.predictions.groupby("split")["cutoff_day"].agg(["min", "max"])
    assert cutoffs.loc["train", "max"] < cutoffs.loc["val", "min"]
    assert cutoffs.loc["val", "max"] < cutoffs.loc["test", "min"]


def test_save_artifacts(result, tmp_path) -> None:
    lgb = pytest.importorskip("lightgbm")
    paths = save_artifacts(result, tmp_path / "run")
    assert "preprocess_params" not in paths
    assert all(p.is_file() for p in paths.values())

    meta = json.loads(paths["model_meta"].read_text(encoding="utf-8"))
    assert tuple(meta["feature_columns"]) == result.model.feature_columns
    assert meta["best_iteration"] == result.model.best_iteration
    assert lgb.Booster(model_file=str(paths["model"])).num_trees() == meta["best_iteration"]
    assert len(pd.read_parquet(paths["predictions"])) == len(result.predictions)


def test_pipeline_config_consistency() -> None:
    with pytest.raises(ModelingConfigError):
        PipelineConfig(split=SplitConfig(target_col="y"), evaluation=EvalConfig())
    with pytest.raises(ModelingConfigError):
        PipelineConfig(split=SplitConfig(cutoff_col="cutoff"), evaluation=EvalConfig())


def make_household_tables(n_households: int = 40):
    from propensity.io.loader import HouseholdTables

    rng = np.random.default_rng(1)
    demo_hh = np.arange(1, n_households + 1, 2)  # half of the households have a record
    demographics = pd.DataFrame(
        {
            "household_key": demo_hh,
            "AGE_DESC": rng.choice(["25-34", "45-54", "65+"], size=len(demo_hh)),
            "MARITAL_STATUS_CODE": rng.choice(["A", "B", "U"], size=len(demo_hh)),
            "INCOME_DESC": rng.choice(["Under 15K", "50-74K", "250K+"], size=len(demo_hh)),
            "HOMEOWNER_DESC": rng.choice(["Homeowner", "Renter", "Unknown"], size=len(demo_hh)),
            "HH_COMP_DESC": rng.choice(["Single Male", "2 Adults Kids"], size=len(demo_hh)),
            "HOUSEHOLD_SIZE_DESC": rng.choice(["1", "2", "5+"], size=len(demo_hh)),
            "KID_CATEGORY_DESC": rng.choice(["None/Unknown", "1", "3+"], size=len(demo_hh)),
        }
    )
    campaign_desc = pd.DataFrame(
        {"CAMPAIGN": [1, 2, 3], "START_DAY": [200, 400, 600], "END_DAY": [260, 460, 660]}
    )
    campaign_table = pd.DataFrame(
        {
            "household_key": np.repeat(np.arange(1, n_households + 1), 2),
            "CAMPAIGN": np.tile([1, 3], n_households),
        }
    )
    coupon_redempt = pd.DataFrame(
        {"household_key": np.arange(1, n_households + 1, 3), "DAY": 450}
    )
    return HouseholdTables(demographics, campaign_table, campaign_desc, coupon_redempt)


def test_pipeline_with_household_tables() -> None:
    baskets, household_day = make_tables()
    result = run_training_pipeline(
        baskets,
        household_day,
        PipelineConfig(model=SMALL_MODEL),
        household_tables=make_household_tables(),
    )
    features = set(result.model.feature_columns)
    assert {"has_demographic", "hh_comp", "n_campaigns_received_c", "coupon_discount_share_c"} <= features
    assert result.predictions["y_prob"].between(0, 1).all()
