"""Unit tests for baskets_df, household_day_df, and day-bounded label joins in propensity.io."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from propensity.io import (
    LoaderConfig,
    LoaderConfigError,
    LoaderError,
    build_baskets_and_household_days,
    join_baskets_to_labels,
    join_household_days_to_labels,
    load_processed_tables,
    save_processed_tables,
)


def _sample_products() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "PRODUCT_ID": 1,
                "DEPARTMENT": "PRODUCE",
                "COMMODITY_DESC": "APPLES",
                "SUB_COMMODITY_DESC": "GALA",
                "BRAND": "National",
            },
            {
                "PRODUCT_ID": 2,
                "DEPARTMENT": "GROCERY",
                "COMMODITY_DESC": "FLUID MILK PRODUCTS",
                "SUB_COMMODITY_DESC": "MILK",
                "BRAND": "Private",
            },
            {
                "PRODUCT_ID": 3,
                "DEPARTMENT": "KIOSK-GAS",
                "COMMODITY_DESC": "FUEL",
                "SUB_COMMODITY_DESC": "GASOLINE-REG UNLEADED",
                "BRAND": "National",
            },
            {
                "PRODUCT_ID": 4,
                "DEPARTMENT": "MISC SALES TRAN",
                "COMMODITY_DESC": "COUPON/MISC ITEMS",
                "SUB_COMMODITY_DESC": "GASOLINE-REG UNLEADED",
                "BRAND": "Private",
            },
            {
                "PRODUCT_ID": 5,
                "DEPARTMENT": " ",
                "COMMODITY_DESC": "UNKNOWN",
                "SUB_COMMODITY_DESC": "UNKNOWN",
                "BRAND": "National",
            },
        ]
    )


def _sample_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # HH 1, Day 2: two baskets on the first shopping day -> both gaps must be NaN
            {
                "household_key": 1,
                "BASKET_ID": 101,
                "DAY": 2,
                "STORE_ID": 10,
                "PRODUCT_ID": 1,
                "QUANTITY": 3,
                "SALES_VALUE": 6.0,
                "COUPON_DISC": 0.0,
                "COUPON_MATCH_DISC": 0.0,
            },
            {
                "household_key": 1,
                "BASKET_ID": 101,
                "DAY": 2,
                "STORE_ID": 10,
                "PRODUCT_ID": 2,
                "QUANTITY": 2,
                "SALES_VALUE": 4.0,
                "COUPON_DISC": -1.0,
                "COUPON_MATCH_DISC": 0.0,
            },
            {
                "household_key": 1,
                "BASKET_ID": 102,
                "DAY": 2,
                "STORE_ID": 11,
                "PRODUCT_ID": 3,
                "QUANTITY": 10005,  # gas volume in thousandths of gallons -> 1 item
                "SALES_VALUE": 25.0,
                "COUPON_DISC": 0.0,
                "COUPON_MATCH_DISC": 0.0,
            },
            # HH 1, Day 7: two baskets on same day -> BOTH must get gap = 7 - 2 = 5
            {
                "household_key": 1,
                "BASKET_ID": 103,
                "DAY": 7,
                "STORE_ID": 10,
                "PRODUCT_ID": 2,
                "QUANTITY": 1,
                "SALES_VALUE": 5.0,
                "COUPON_DISC": 0.0,
                "COUPON_MATCH_DISC": 0.0,
            },
            {
                "household_key": 1,
                "BASKET_ID": 104,
                "DAY": 7,
                "STORE_ID": 12,
                "PRODUCT_ID": 4,  # gas under MISC SALES TRAN
                "QUANTITY": 8500,
                "SALES_VALUE": 20.0,
                "COUPON_DISC": 0.0,
                "COUPON_MATCH_DISC": 0.0,
            },
            # HH 1, Day 10: zero-price promotional line -> excluded from valid baskets
            {
                "household_key": 1,
                "BASKET_ID": 105,
                "DAY": 10,
                "STORE_ID": 10,
                "PRODUCT_ID": 1,
                "QUANTITY": 1,
                "SALES_VALUE": 0.0,
                "COUPON_DISC": 0.0,
                "COUPON_MATCH_DISC": 0.0,
            },
            # HH 1, Day 12: basket with blank-department product -> gap = 12 - 7 = 5 (not 12 - 10)
            {
                "household_key": 1,
                "BASKET_ID": 106,
                "DAY": 12,
                "STORE_ID": 10,
                "PRODUCT_ID": 5,
                "QUANTITY": 2,
                "SALES_VALUE": 8.0,
                "COUPON_DISC": 0.0,
                "COUPON_MATCH_DISC": -0.5,
            },
        ]
    )


def test_baskets_and_household_day_tables_metrics_and_same_day_gaps() -> None:
    baskets_df, hh_day_df = build_baskets_and_household_days(
        _sample_transactions(),
        _sample_products(),
    )

    assert list(baskets_df["BASKET_ID"]) == [101, 102, 103, 104, 106]
    b = baskets_df.set_index("BASKET_ID")

    # Same-day first shopping day -> both baskets have NaN gap
    assert np.isnan(b.loc[101, "inter_shopping_day_gap"])
    assert np.isnan(b.loc[102, "inter_shopping_day_gap"])

    # Same-day subsequent shopping day (Day 7 after Day 2) -> both get 5.0
    assert b.loc[103, "inter_shopping_day_gap"] == pytest.approx(5.0)
    assert b.loc[104, "inter_shopping_day_gap"] == pytest.approx(5.0)

    # Zero-price Day 10 ignored -> Day 12 gap is 12 - 7 = 5.0
    assert b.loc[106, "inter_shopping_day_gap"] == pytest.approx(5.0)

    # Basket 101: PRODUCE ($6, qty 3) + Private GROCERY ($4, qty 2, coupon)
    assert b.loc[101, "basket_spend"] == pytest.approx(10.0)
    assert b.loc[101, "basket_items"] == 5
    assert b.loc[101, "n_departments"] == 2
    assert bool(b.loc[101, "has_perishable"]) is True
    assert b.loc[101, "perishable_spend"] == pytest.approx(6.0)
    assert b.loc[101, "private_spend"] == pytest.approx(4.0)
    assert bool(b.loc[101, "is_gas_only"]) is False
    assert bool(b.loc[101, "used_coupon"]) is True
    assert b.loc[101, "coupon_discount"] == pytest.approx(1.0)
    assert b.loc[103, "coupon_discount"] == pytest.approx(0.0)

    # Basket 102 & 104: gas-only baskets (both KIOSK-GAS and MISC SALES TRAN gas)
    assert bool(b.loc[102, "is_gas_only"]) is True
    assert b.loc[102, "basket_items"] == 1
    assert bool(b.loc[104, "is_gas_only"]) is True
    assert b.loc[104, "private_spend"] == pytest.approx(0.0)

    # Basket 106: blank department excluded from n_departments and household_day_df
    assert b.loc[106, "n_departments"] == 0
    assert bool(b.loc[106, "used_coupon"]) is True
    assert b.loc[106, "coupon_discount"] == pytest.approx(0.5)

    expected_hh_days = [
        (1, 2, "GROCERY"),
        (1, 2, "KIOSK-GAS"),
        (1, 2, "PRODUCE"),
        (1, 7, "GROCERY"),
        (1, 7, "MISC SALES TRAN"),
    ]
    assert list(hh_day_df.itertuples(index=False, name=None)) == expected_hh_days


def test_join_baskets_and_household_days_to_labels_strict_day_bounds() -> None:
    baskets_df, hh_day_df = build_baskets_and_household_days(
        _sample_transactions(),
        _sample_products(),
    )
    labels = pd.DataFrame(
        [
            {"household_key": 1, "cutoff_day": 7, "label": 1},
            {"household_key": 1, "cutoff_day": 12, "label": 1},
            {"household_key": 1, "cutoff_day": 20, "label": 0},
        ]
    )

    # Default lookback_days=None -> all baskets from first_purchase_day up to DAY < cutoff_day
    joined_all = join_baskets_to_labels(baskets_df, labels)
    assert list(joined_all.loc[joined_all["cutoff_day"] == 7, "BASKET_ID"]) == [101, 102]
    assert list(joined_all.loc[joined_all["cutoff_day"] == 12, "BASKET_ID"]) == [
        101,
        102,
        103,
        104,
    ]
    assert list(joined_all.loc[joined_all["cutoff_day"] == 20, "BASKET_ID"]) == [
        101,
        102,
        103,
        104,
        106,
    ]

    # Optional lookback_days=10 at cutoff 20 -> keeps [10, 20), so only Day 12 (basket 106)
    joined_10d = join_baskets_to_labels(baskets_df, labels, lookback_days=10)
    assert list(joined_10d.loc[joined_10d["cutoff_day"] == 20, "BASKET_ID"]) == [106]

    # Household-day join strictly respects DAY < cutoff_day
    joined_hh_days = join_household_days_to_labels(hh_day_df, labels)
    assert (joined_hh_days["DAY"] < joined_hh_days["cutoff_day"]).all()


def test_save_and_load_processed_tables_roundtrip(tmp_path: Path) -> None:
    baskets_df, hh_day_df = build_baskets_and_household_days(
        _sample_transactions(),
        _sample_products(),
    )
    b_path, h_path = save_processed_tables(baskets_df, hh_day_df, output_dir=tmp_path)
    assert b_path.name == "baskets_df.parquet"
    assert h_path.name == "household_day_df.parquet"

    loaded_b, loaded_h = load_processed_tables(tmp_path)
    pd.testing.assert_frame_equal(baskets_df, loaded_b)
    pd.testing.assert_frame_equal(hh_day_df, loaded_h)


def test_loader_validation_errors() -> None:
    with pytest.raises(LoaderConfigError):
        LoaderConfig(household_col="")
    with pytest.raises(LoaderError):
        dup_labels = pd.DataFrame(
            [{"household_key": 1, "cutoff_day": 10}, {"household_key": 1, "cutoff_day": 10}]
        )
        baskets_df, _ = build_baskets_and_household_days(
            _sample_transactions(), _sample_products()
        )
        join_baskets_to_labels(baskets_df, dup_labels)
