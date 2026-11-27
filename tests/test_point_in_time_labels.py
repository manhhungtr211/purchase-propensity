"""Tests for point-in-time binary label extraction on [d, d + H - 1]."""

from __future__ import annotations

import pandas as pd
import pytest

from propensity.features.config import (
    FeatureConfigError,
    LabelInputSchemaConfig,
    LabelOutputConfig,
    PointInTimeLabelConfig,
)
from propensity.features.point_in_time_features import PointInTimeFeatureExtractor
from propensity.features.point_in_time_labels import (
    PointInTimeLabelError,
    PointInTimeLabelExtractor,
)
from propensity.time_config import TimeConfig


def bk(hh: int, day: int, basket: int, spend: float = 10.0) -> dict:
    """Build one basket row matching loader schema."""
    return {
        "household_key": hh,
        "BASKET_ID": basket,
        "DAY": day,
        "STORE_ID": 1,
        "basket_spend": spend,
        "basket_items": 2,
        "n_departments": 1,
        "has_perishable": False,
        "perishable_spend": 0.0,
        "private_spend": 0.0,
        "is_gas_only": False,
        "used_coupon": False,
        "coupon_discount": 0.0,
    }


def make_inputs(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create synthetic (baskets_df, household_day_df) matching loader contract."""
    b = pd.DataFrame(rows)
    days = (
        b[["household_key", "DAY"]]
        .drop_duplicates()
        .sort_values(["household_key", "DAY"], ignore_index=True)
    )
    days["inter_shopping_day_gap"] = (
        days.groupby("household_key")["DAY"].diff().astype("float64")
    )
    b = b.merge(days, on=["household_key", "DAY"])
    hd = days[["household_key", "DAY"]].assign(DEPARTMENT="GROCERY")
    return b, hd


def test_closed_window_d_to_d_plus_6_boundaries() -> None:
    rows = [
        bk(1, 9, 101),
        bk(2, 1, 201),
        bk(2, 10, 202),  # exact d
        bk(3, 1, 301),
        bk(3, 16, 302),  # exact d + 6
        bk(4, 1, 401),
        bk(4, 17, 402),  # d + 7 (outside [10, 16])
    ]
    b, _ = make_inputs(rows)
    labels = PointInTimeLabelExtractor(b).extract_labels_for_cutoff(10, horizon_days=7)

    assert list(labels.columns) == ["household_key", "cutoff_day", "target"]
    got = dict(zip(labels["household_key"], labels["target"], strict=True))
    assert got == {1: 0, 2: 1, 3: 1, 4: 0}


def test_eligibility_excludes_households_first_seen_on_or_after_cutoff() -> None:
    rows = [
        bk(1, 5, 101),
        bk(1, 12, 102),
        bk(2, 10, 201),  # first purchase ON cutoff d=10 -> excluded
        bk(3, 14, 301),  # first purchase AFTER cutoff d=10 -> excluded
        bk(99, 20, 991),
    ]
    b, _ = make_inputs(rows)
    labels = PointInTimeLabelExtractor(b).extract_labels_for_cutoff(10, horizon_days=7)
    assert list(labels["household_key"]) == [1]
    assert int(labels.iloc[0]["target"]) == 1


def test_exact_key_alignment_with_point_in_time_feature_extractor() -> None:
    rows = [
        bk(1, 2, 101),
        bk(1, 8, 102),
        bk(2, 12, 201),
        bk(2, 19, 202),
        bk(3, 1, 301),
        bk(4, 30, 401),
    ]
    b, hd = make_inputs(rows)
    cutoffs = [10, 17, 24]

    feats = PointInTimeFeatureExtractor(b, hd).extract_multi_cutoff_features(cutoffs)
    labels = PointInTimeLabelExtractor(b).extract_multi_cutoff_labels(cutoffs)

    pd.testing.assert_frame_equal(
        feats[["household_key", "cutoff_day"]],
        labels[["household_key", "cutoff_day"]],
    )


def test_incomplete_horizon_raises_unless_disabled_in_config() -> None:
    b, _ = make_inputs([bk(1, 3, 101), bk(1, 12, 102)])
    ex = PointInTimeLabelExtractor(b)

    assert int(ex.extract_labels_for_cutoff(6, horizon_days=7).iloc[0]["target"]) == 1
    with pytest.raises(PointInTimeLabelError, match="vượt quá max_day"):
        ex.extract_labels_for_cutoff(7, horizon_days=7)

    relaxed = PointInTimeLabelExtractor(
        b, config=PointInTimeLabelConfig(enforce_complete_window=False)
    )
    assert int(relaxed.extract_labels_for_cutoff(15, horizon_days=7).iloc[0]["target"]) == 0


def test_multi_cutoff_default_grid_and_uniqueness() -> None:
    b, _ = make_inputs([bk(1, 5, 101), bk(1, 16, 102), bk(2, 18, 201), bk(2, 35, 202)])
    cfg = PointInTimeLabelConfig(
        time=TimeConfig(
            prediction_window_days=7,
            first_cutoff_day=15,
            last_cutoff_day=29,
            cutoff_step_days=7,
        )
    )
    multi = PointInTimeLabelExtractor(b, config=cfg).extract_multi_cutoff_labels()
    assert not multi.duplicated(["household_key", "cutoff_day"]).any()
    assert multi.loc[multi["cutoff_day"] == 15, ["household_key", "target"]].values.tolist() == [
        [1, 1]
    ]
    assert multi.loc[multi["cutoff_day"] == 29, ["household_key", "target"]].values.tolist() == [
        [1, 0],
        [2, 1],
    ]


def test_validation_errors() -> None:
    b, _ = make_inputs([bk(1, 5, 101), bk(1, 15, 102)])

    with pytest.raises(PointInTimeLabelError):
        PointInTimeLabelExtractor(b.iloc[0:0])
    with pytest.raises(PointInTimeLabelError):
        PointInTimeLabelExtractor(b.drop(columns=["basket_spend"]))
    with pytest.raises(PointInTimeLabelError):
        PointInTimeLabelExtractor(pd.concat([b, b.iloc[[0]]], ignore_index=True))

    b_zero, _ = make_inputs([bk(1, 5, 101, spend=0.0)])
    with pytest.raises(PointInTimeLabelError):
        PointInTimeLabelExtractor(b_zero)

    ex = PointInTimeLabelExtractor(b)
    with pytest.raises(PointInTimeLabelError):
        ex.extract_labels_for_cutoff(0)
    with pytest.raises(PointInTimeLabelError):
        ex.extract_labels_for_cutoff(3, horizon_days=7)  # no household before t0=3
    with pytest.raises(PointInTimeLabelError):
        ex.extract_multi_cutoff_labels([6, 6])

    with pytest.raises(FeatureConfigError):
        LabelInputSchemaConfig(household_col="")
    with pytest.raises(FeatureConfigError):
        LabelOutputConfig(key_columns=("household_key",))
