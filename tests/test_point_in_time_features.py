"""Tests for point-in-time feature extraction (synthetic baskets_df / household_day_df)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from propensity.features.config import (
    CadenceConfig,
    ExtendedFeatureConfig,
    FeatureConfigError,
    FlagConfig,
    InputSchemaConfig,
    OutputColumnsConfig,
    PointInTimeFeatureConfig,
    TrendConfig,
)
from propensity.features.point_in_time_features import (
    PointInTimeFeatureError,
    PointInTimeFeatureExtractor,
)
from propensity.time_config import TimeConfig, TimeConfigError


def bk(
    hh: int,
    day: int,
    basket: int,
    spend: float = 10.0,
    store: int = 1,
    items: int = 1,
    n_dep: int = 1,
    perish: bool = False,
    perish_spend: float = 0.0,
    private: float = 0.0,
    gas: bool = False,
    coupon: bool = False,
) -> dict:
    """One basket row with the loader's column names."""
    return {
        "household_key": hh,
        "BASKET_ID": basket,
        "DAY": day,
        "STORE_ID": store,
        "basket_spend": spend,
        "basket_items": items,
        "n_departments": n_dep,
        "has_perishable": perish,
        "perishable_spend": perish_spend,
        "private_spend": private,
        "is_gas_only": gas,
        "used_coupon": coupon,
    }


def make_inputs(
    basket_rows: list[dict], dept_rows: list[tuple] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build (baskets_df, household_day_df) the way the loader does."""
    b = pd.DataFrame(basket_rows)
    days = (
        b[["household_key", "DAY"]]
        .drop_duplicates()
        .sort_values(["household_key", "DAY"], ignore_index=True)
    )
    days["inter_shopping_day_gap"] = (
        days.groupby("household_key")["DAY"].diff().astype("float64")
    )
    b = b.merge(days, on=["household_key", "DAY"])
    if dept_rows is None:
        hd = days[["household_key", "DAY"]].assign(DEPARTMENT="GROCERY")
    else:
        hd = pd.DataFrame(dept_rows, columns=["household_key", "DAY", "DEPARTMENT"])
    return b, hd


def extractor(rows: list[dict], dept_rows: list[tuple] | None = None, **kw):
    b, hd = make_inputs(rows, dept_rows)
    return PointInTimeFeatureExtractor(b, hd, **kw)


BASIC = [bk(1, 1, 101), bk(1, 3, 102), bk(1, 8, 103)]


def test_basic_core_features() -> None:
    row = extractor(BASIC).extract_features_for_cutoff(10).iloc[0]
    assert row["recency_c"] == 2
    assert row["tenure_c"] == 9
    assert row["n_purchase_days_c"] == 3
    assert row["F_c"] == pytest.approx(3 / (9 / 7))
    assert row["weekly_coverage_c"] == pytest.approx(1.0)
    assert row["spend_per_trip_c"] == pytest.approx(10.0)
    assert row["median_ipt_c"] == pytest.approx(3.5)
    assert row["cv_ipt_c"] == pytest.approx(np.sqrt(4.5) / 3.5)
    assert row["lapse_ratio_c"] == pytest.approx(2 / 3.5)


def test_same_day_baskets_do_not_create_zero_gap() -> None:
    rows = [bk(2, 1, 201, 5.0), bk(2, 1, 202, 5.0), bk(2, 5, 203, 5.0)]
    row = extractor(rows).extract_features_for_cutoff(6).iloc[0]
    assert row["n_purchase_days_c"] == 2
    assert row["median_ipt_c"] == 4
    assert row["spend_per_trip_c"] == pytest.approx(5.0)


def test_no_leakage_from_cutoff_onward() -> None:
    extra_b = [bk(1, 10, 104, 99.0), bk(1, 12, 105, 99.0), bk(3, 11, 301, 5.0)]
    base = extractor(BASIC).extract_features_for_cutoff(10)
    b, hd = make_inputs(BASIC + extra_b)
    hd = pd.concat(
        [hd, pd.DataFrame([(1, 10, "MEAT"), (1, 12, "DELI")], columns=hd.columns)],
        ignore_index=True,
    )
    more = PointInTimeFeatureExtractor(b, hd).extract_features_for_cutoff(10)
    pd.testing.assert_frame_equal(base, more)


def test_household_first_purchase_on_cutoff_is_excluded() -> None:
    feats = extractor(BASIC + [bk(4, 10, 401)]).extract_features_for_cutoff(10)
    assert set(feats["household_key"]) == {1}


def test_null_rules_and_flags() -> None:
    rows = [bk(5, 1, 501), bk(6, 1, 601), bk(6, 4, 602)]
    feats = extractor(rows).extract_features_for_cutoff(10).set_index("household_key")
    assert np.isnan(feats.loc[5, "median_ipt_c"]) and feats.loc[5, "flag_no_ipt"] == 1
    assert feats.loc[6, "median_ipt_c"] == 3
    assert np.isnan(feats.loc[6, "cv_ipt_c"]) and feats.loc[6, "flag_no_cv"] == 1
    assert feats.loc[6, "flag_no_trend"] == 1
    assert feats.loc[5, "flag_short_history"] == 1


def test_recent_ipt_ratio() -> None:
    days = [1, 5, 9, 13, 17, 21, 25, 33, 41, 49]  # gaps: six 4s then three 8s
    row = extractor([bk(7, d, 700 + d) for d in days]).extract_features_for_cutoff(60).iloc[0]
    assert row["recent_ipt_ratio_c"] == pytest.approx(2.0)
    short = extractor(BASIC).extract_features_for_cutoff(10)
    assert np.isnan(short.iloc[0]["recent_ipt_ratio_c"])


def test_basket_characteristic_features() -> None:
    rows = [
        bk(8, 1, 801, 10.0, store=1, items=3, n_dep=2, perish=True, perish_spend=4.0,
           private=2.0, coupon=True),
        bk(8, 3, 802, 30.0, store=2, items=5, n_dep=4),
        bk(8, 4, 803, 20.0, store=2, items=4, n_dep=3, perish=True, perish_spend=6.0),
    ]
    row = extractor(rows).extract_features_for_cutoff(6).iloc[0]
    assert row["median_basket_spend_c"] == pytest.approx(20.0)
    assert row["median_basket_items_c"] == pytest.approx(4.0)
    assert row["mean_basket_departments_c"] == pytest.approx(3.0)
    assert row["perishable_basket_share_c"] == pytest.approx(2 / 3)
    assert row["perishable_spend_share_c"] == pytest.approx(10 / 60)
    assert row["private_spend_share_c"] == pytest.approx(2 / 60)
    assert row["gas_only_basket_share_c"] == pytest.approx(0.0)
    assert row["coupon_basket_share_c"] == pytest.approx(1 / 3)
    assert row["n_stores_c"] == 2
    assert row["last_basket_ratio_c"] == pytest.approx(1.0)  # 20 / median(10, 30)


def test_last_basket_ratio_null_with_few_baskets() -> None:
    row = extractor([bk(9, 1, 901), bk(9, 3, 902)]).extract_features_for_cutoff(6).iloc[0]
    assert np.isnan(row["last_basket_ratio_c"])


def test_department_mix_features() -> None:
    rows = [bk(11, 1, 1101), bk(11, 3, 1102), bk(11, 4, 1103)]
    depts = [
        (11, 1, "GROCERY"),
        (11, 1, "PRODUCE"),
        (11, 3, "GROCERY"),
        (11, 4, "MEAT"),
    ]
    row = extractor(rows, depts).extract_features_for_cutoff(6).iloc[0]
    assert row["n_departments_c"] == 3
    assert row["dept_entropy_c"] == pytest.approx(1.5)  # shares 0.5, 0.25, 0.25 (log2)


def test_multi_cutoff_matches_single_and_keys_unique() -> None:
    ex = extractor(BASIC)
    multi = ex.extract_multi_cutoff_features([9, 10, 14])
    assert not multi.duplicated(["household_key", "cutoff_day"]).any()
    single = ex.extract_features_for_cutoff(10)
    got = multi.loc[multi["cutoff_day"] == 10].reset_index(drop=True)
    pd.testing.assert_frame_equal(single, got)


def test_invalid_input_raises() -> None:
    with pytest.raises(PointInTimeFeatureError):
        extractor([bk(1, 1, 101, spend=0.0)])
    b, hd = make_inputs(BASIC)
    with pytest.raises(PointInTimeFeatureError):
        PointInTimeFeatureExtractor(b.drop(columns=["basket_spend"]), hd)
    with pytest.raises(PointInTimeFeatureError):
        PointInTimeFeatureExtractor(b, hd.drop(columns=["DEPARTMENT"]))
    with pytest.raises(PointInTimeFeatureError):
        PointInTimeFeatureExtractor(pd.concat([b, b.iloc[[0]]], ignore_index=True), hd)
    with pytest.raises(PointInTimeFeatureError):
        extractor(BASIC).extract_multi_cutoff_features([10, 10])


def test_time_config_grid_and_validation() -> None:
    assert TimeConfig().cutoffs[0] == 140 and TimeConfig().cutoffs[-1] == 700
    assert len(TimeConfig().cutoffs) == 81
    with pytest.raises(TimeConfigError):
        TimeConfig(last_cutoff_day=141)


def test_feature_config_validation() -> None:
    with pytest.raises(FeatureConfigError):
        InputSchemaConfig(household_col="")
    with pytest.raises(FeatureConfigError):
        InputSchemaConfig(household_col="DAY")
    with pytest.raises(FeatureConfigError):
        OutputColumnsConfig(key_columns=("household_key",))
    with pytest.raises(FeatureConfigError):
        CadenceConfig(min_days_for_cv=2)
    with pytest.raises(FeatureConfigError):
        CadenceConfig(min_gaps_for_cv_drop_max=2)
    with pytest.raises(FeatureConfigError):
        CadenceConfig(iqr_lower_quantile=0.8, iqr_upper_quantile=0.2)
    with pytest.raises(FeatureConfigError):
        TrendConfig(recent_gaps=4, min_gaps_for_trend=4)
    with pytest.raises(FeatureConfigError):
        ExtendedFeatureConfig(min_baskets_for_last_basket_ratio=1)
    with pytest.raises(FeatureConfigError):
        ExtendedFeatureConfig(entropy_log_base=1.0)
    with pytest.raises(FeatureConfigError):
        PointInTimeFeatureConfig(
            schema=InputSchemaConfig(household_col="hh_id"),
            columns=OutputColumnsConfig(key_columns=("household_key", "cutoff_day")),
        )


def test_custom_config_overrides_thresholds_and_time_grid() -> None:
    days = [1, 5, 9, 13, 17, 21]  # 6 days -> 5 gaps, all equal to 4
    rows = [bk(10, d, 1000 + d, 12.0) for d in days]
    custom_cfg = PointInTimeFeatureConfig(
        trend=TrendConfig(recent_gaps=2, min_gaps_for_trend=4),
        flags=FlagConfig(short_history_days=5),
        time=TimeConfig(
            prediction_window_days=7,
            first_cutoff_day=15,
            last_cutoff_day=29,
            cutoff_step_days=7,
        ),
    )
    panel = extractor(rows, config=custom_cfg).extract_multi_cutoff_features()
    assert list(panel["cutoff_day"]) == [15, 22, 29]
    row29 = panel.loc[panel["cutoff_day"] == 29].iloc[0]
    assert row29["recent_ipt_ratio_c"] == pytest.approx(1.0)
    assert row29["flag_short_history"] == 0
    assert row29["flag_no_trend"] == 0
