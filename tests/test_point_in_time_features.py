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
    discount: float = 0.0,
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
        "coupon_discount": discount,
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


# ------------------------------------------------------------ window features
# Household 20, cutoff 100. Baskets (spend 10 each) on days 99 (x2), 95, 80, 50, 10
# -> ages 1, 1, 5, 20, 50, 90; tenure = 90 -> 12 full weeks of history.
WINDOW_ROWS = [
    bk(20, 99, 2001),
    bk(20, 99, 2002),
    bk(20, 95, 2003),
    bk(20, 80, 2004),
    bk(20, 50, 2005),
    bk(20, 10, 2006),
]
WINDOW_DEPTS = [
    (20, 99, "GROCERY"),
    (20, 95, "MEAT"),
    (20, 80, "GROCERY"),
    (20, 50, "DELI"),
    (20, 10, "PRODUCE"),
]


def window_row() -> pd.Series:
    return extractor(WINDOW_ROWS, WINDOW_DEPTS).extract_features_for_cutoff(100).iloc[0]


def test_window_counts_rates_and_shares() -> None:
    row = window_row()
    expected = {7: 3, 14: 3, 30: 4, 60: 5, 90: 6, 120: 6, 150: 6, 180: 6}
    for w, n in expected.items():
        assert row[f"n_baskets_{w}d_c"] == n
    assert row["n_baskets_total_c"] == 6
    assert row["basket_rate_7d_c"] == pytest.approx(3 / 7)
    assert row["basket_rate_180d_c"] == pytest.approx(6 / 90)  # min(180, tenure=90)
    assert row["basket_share_7d_c"] == pytest.approx(0.5)
    assert row["basket_ratio_7_30_c"] == pytest.approx(3 / 4)
    assert row["basket_ratio_14_60_c"] == pytest.approx(3 / 5)
    assert row["basket_ratio_30_180_c"] == pytest.approx(4 / 6)


def test_window_days_spend_weeks_and_departments() -> None:
    row = window_row()
    assert row["n_days_7d_c"] == 2
    assert row["n_days_30d_c"] == 3
    assert row["n_days_180d_c"] == 5
    assert row["spend_7d_c"] == pytest.approx(30.0)
    assert row["spend_per_basket_7d_c"] == pytest.approx(10.0)
    assert row["days_ratio_7_30_c"] == pytest.approx(2 / 3)
    assert row["spend_ratio_7_30_c"] == pytest.approx(30 / 40)
    assert row["active_weeks_7d_c"] == 1
    assert row["active_weeks_30d_c"] == 2
    assert row["n_depts_7d_c"] == 2
    assert row["n_depts_30d_c"] == 2
    assert row["n_depts_60d_c"] == 3
    assert row["n_depts_90d_c"] == 4


def test_overdue_days() -> None:
    row = window_row()  # gaps 40, 30, 15, 4 -> median 22.5; recency 1
    assert row["overdue_days_c"] == pytest.approx(1 - 22.5)


def test_weekly_volatility_four_weeks_and_all_history() -> None:
    row = window_row()
    # 4 weeks back from cutoff: purchase days per week = [2, 0, 1, 0]
    counts = np.array([2, 0, 1, 0])
    std = counts.std(ddof=1)
    assert row["weekly_frequency_std_4w_c"] == pytest.approx(std)
    assert row["weekly_frequency_cv_4w_c"] == pytest.approx(std / counts.mean())
    assert row["weekly_coverage_4w_c"] == pytest.approx(0.5)
    assert row["max_inactive_weeks_4w_c"] == 1
    # all history: 12 full weeks, purchases in weeks 0, 2, 7 (day 10 is in partial week 12)
    full = np.zeros(12)
    full[[0, 2, 7]] = [2, 1, 1]
    assert row["weekly_frequency_std_c"] == pytest.approx(full.std(ddof=1))
    assert row["weekly_coverage_c"] == pytest.approx(3 / 12)
    assert row["max_inactive_weeks_c"] == 4


def test_window_zero_denominator_and_short_history_give_nan() -> None:
    rows = WINDOW_ROWS + [bk(21, 10, 2101), bk(21, 20, 2102), bk(22, 90, 2201)]
    feats = extractor(rows).extract_features_for_cutoff(100).set_index("household_key")
    # household 21: no basket in the last 30 days
    assert feats.loc[21, "n_baskets_30d_c"] == 0
    assert np.isnan(feats.loc[21, "basket_ratio_7_30_c"])
    assert np.isnan(feats.loc[21, "spend_per_basket_7d_c"])
    assert feats.loc[21, "weekly_frequency_std_4w_c"] == pytest.approx(0.0)
    assert np.isnan(feats.loc[21, "weekly_frequency_cv_4w_c"])
    assert feats.loc[21, "weekly_coverage_4w_c"] == pytest.approx(0.0)
    assert feats.loc[21, "max_inactive_weeks_4w_c"] == 4
    # household 22: tenure 10 -> only 1 full week, too few for std/cv
    assert np.isnan(feats.loc[22, "weekly_frequency_std_c"])
    assert feats.loc[22, "weekly_coverage_c"] == pytest.approx(0.0)  # day 90 is in partial week
    assert feats.loc[22, "basket_rate_30d_c"] == pytest.approx(1 / 10)


def test_window_config_validation() -> None:
    from propensity.features.config import WindowConfig

    with pytest.raises(FeatureConfigError):
        WindowConfig(ratio_pairs=((30, 7),))
    with pytest.raises(FeatureConfigError):
        WindowConfig(ratio_pairs=((7, 45),))
    with pytest.raises(FeatureConfigError):
        WindowConfig(day_windows=(7, 7))
    with pytest.raises(FeatureConfigError):
        WindowConfig(min_weeks_for_volatility=1)
    assert len(WindowConfig().output_columns) == len(set(WindowConfig().output_columns))


# ------------------------------------------------ coupon / household / campaign
COUPON_ROWS = [
    bk(30, 10, 3001, 20.0, coupon=True, discount=2.0),
    bk(30, 50, 3002, 10.0),
    bk(30, 95, 3003, 30.0, coupon=True, discount=3.0),
    bk(30, 99, 3004, 40.0),
    bk(31, 60, 3101, 15.0),
]
DEMOGRAPHICS = pd.DataFrame(
    {
        "household_key": [30],
        "AGE_DESC": ["45-54"],
        "MARITAL_STATUS_CODE": ["A"],
        "INCOME_DESC": ["50-74K"],
        "HOMEOWNER_DESC": ["Homeowner"],
        "HH_COMP_DESC": ["2 Adults Kids"],
        "HOUSEHOLD_SIZE_DESC": ["5+"],
        "KID_CATEGORY_DESC": ["None/Unknown"],
    }
)
CAMPAIGN_DESC = pd.DataFrame(
    {"CAMPAIGN": [1, 2, 3], "START_DAY": [40, 60, 100], "END_DAY": [120, 80, 150]}
)
CAMPAIGN_TABLE = pd.DataFrame({"household_key": [30, 30, 30, 31], "CAMPAIGN": [1, 2, 3, 2]})
COUPON_REDEMPT = pd.DataFrame({"household_key": [30, 30, 30], "DAY": [50, 95, 100]})


def household_extractor() -> PointInTimeFeatureExtractor:
    b, hd = make_inputs(COUPON_ROWS)
    return PointInTimeFeatureExtractor(
        b,
        hd,
        demographics=DEMOGRAPHICS,
        campaign_table=CAMPAIGN_TABLE,
        campaign_desc=CAMPAIGN_DESC,
        coupon_redempt=COUPON_REDEMPT,
    )


def test_coupon_all_history_features() -> None:
    feats = extractor(COUPON_ROWS).extract_features_for_cutoff(100).set_index("household_key")
    assert feats.loc[30, "used_coupon_ever_c"] == 1
    assert feats.loc[30, "n_coupon_baskets_c"] == 2
    assert feats.loc[30, "days_since_last_coupon_c"] == 5
    assert feats.loc[30, "coupon_discount_c"] == pytest.approx(5.0)
    assert feats.loc[30, "coupon_discount_share_c"] == pytest.approx(5 / 100)
    assert feats.loc[31, "used_coupon_ever_c"] == 0
    assert np.isnan(feats.loc[31, "days_since_last_coupon_c"])
    assert feats.loc[31, "coupon_discount_share_c"] == pytest.approx(0.0)


def test_coupon_window_features() -> None:
    row = extractor(COUPON_ROWS).extract_features_for_cutoff(100).set_index("household_key").loc[30]
    assert row["n_coupon_baskets_7d_c"] == 1
    assert row["coupon_basket_share_7d_c"] == pytest.approx(1 / 2)
    assert row["coupon_discount_share_7d_c"] == pytest.approx(3 / 70)
    assert row["n_coupon_baskets_90d_c"] == 2  # day 10 has age 90
    assert row["coupon_basket_share_90d_c"] == pytest.approx(2 / 4)
    assert row["coupon_discount_share_90d_c"] == pytest.approx(5 / 100)


def test_household_features_from_demographics() -> None:
    feats = household_extractor().extract_features_for_cutoff(100).set_index("household_key")
    assert feats.loc[30, "has_demographic"] == 1
    assert feats.loc[30, "age_ord"] == 4
    assert feats.loc[30, "income_ord"] == 5
    assert feats.loc[30, "household_size"] == 5
    assert feats.loc[30, "n_kids"] == 0
    assert feats.loc[30, "marital_status"] == "A"
    assert feats.loc[30, "hh_comp"] == "2 Adults Kids"
    assert feats.loc[31, "has_demographic"] == 0
    assert np.isnan(feats.loc[31, "age_ord"])
    assert pd.isna(feats.loc[31, "marital_status"])
    assert isinstance(feats["marital_status"].dtype, pd.CategoricalDtype)
    assert list(feats["marital_status"].cat.categories) == ["A", "B", "U"]


def test_campaign_features_use_only_past_events() -> None:
    feats = household_extractor().extract_features_for_cutoff(100).set_index("household_key")
    # campaign 3 starts on day 100 and redemption on day 100 are not before the cutoff
    assert feats.loc[30, "n_campaigns_received_c"] == 2
    assert feats.loc[30, "in_active_campaign_c"] == 1
    assert feats.loc[30, "n_redemptions_c"] == 2
    assert feats.loc[30, "days_since_last_redemption_c"] == 5
    assert feats.loc[30, "redemption_per_campaign_c"] == pytest.approx(1.0)
    assert feats.loc[31, "n_campaigns_received_c"] == 1
    assert feats.loc[31, "in_active_campaign_c"] == 0  # campaign 2 ended on day 80
    assert feats.loc[31, "n_redemptions_c"] == 0
    assert np.isnan(feats.loc[31, "days_since_last_redemption_c"])
    assert feats.loc[31, "redemption_per_campaign_c"] == pytest.approx(0.0)


def test_optional_groups_absent_without_tables() -> None:
    feats = extractor(COUPON_ROWS).extract_features_for_cutoff(100)
    assert "has_demographic" not in feats.columns
    assert "n_campaigns_received_c" not in feats.columns
    assert "coupon_discount_share_c" in feats.columns


def test_multi_cutoff_keeps_categories() -> None:
    panel = household_extractor().extract_multi_cutoff_features([70, 100])
    assert isinstance(panel["hh_comp"].dtype, pd.CategoricalDtype)
    assert set(panel["cutoff_day"]) == {70, 100}


def test_household_input_errors() -> None:
    b, hd = make_inputs(COUPON_ROWS)
    with pytest.raises(PointInTimeFeatureError):
        PointInTimeFeatureExtractor(b, hd, campaign_table=CAMPAIGN_TABLE)
    with pytest.raises(PointInTimeFeatureError):
        PointInTimeFeatureExtractor(b, hd, demographics=DEMOGRAPHICS.drop(columns="AGE_DESC"))
    with pytest.raises(PointInTimeFeatureError):
        PointInTimeFeatureExtractor(b, hd, demographics=pd.concat([DEMOGRAPHICS, DEMOGRAPHICS]))
    with pytest.raises(PointInTimeFeatureError):
        PointInTimeFeatureExtractor(b.drop(columns="coupon_discount"), hd)
