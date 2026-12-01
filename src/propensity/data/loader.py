"""Join & materialization loader for baskets_df, household_day_df, and label joins.

Builds two compact pre-aggregated tables from raw Dunnhumby transactions and products:
1. ``baskets_df`` — one row per valid basket ``(household_key, BASKET_ID)`` with
   ``inter_shopping_day_gap`` (days since the household's previous distinct shopping day),
   basket spend/items, department count, perishable/private spend, gas-only flag, coupon flag,
   and ``coupon_discount`` (positive amount: ``-(COUPON_DISC + COUPON_MATCH_DISC)``).
2. ``household_day_df`` — one row per ``(household_key, DAY, DEPARTMENT)`` bought on that day.

Also provides leakage-safe join helpers (``join_baskets_to_labels`` and
``join_household_days_to_labels``) that bound historical records strictly to
``DAY < cutoff_day`` (back to ``first_purchase_day``, or within ``lookback_days`` if specified).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from propensity.config.data import LoaderConfig, loader_config
from propensity.data.csv import read_csv
from propensity.data.schema.dunnhumby import (
    CAMPAIGN_DESC_SPEC,
    CAMPAIGN_TABLE_SPEC,
    COUPON_REDEMPT_SPEC,
    DEMOGRAPHIC_SPEC,
    PRODUCT_SPEC,
    TRANSACTION_SPEC,
)

logger = logging.getLogger(__name__)


class LoaderError(ValueError):
    """Raised when input frames or join arguments violate loader contracts."""


@dataclass(frozen=True, slots=True)
class HouseholdTables:
    """Raw household-level tables used for demographic and campaign/coupon features."""

    demographics: pd.DataFrame
    campaign_table: pd.DataFrame
    campaign_desc: pd.DataFrame
    coupon_redempt: pd.DataFrame


def build_baskets_and_household_days(
    transactions: pd.DataFrame,
    products: pd.DataFrame,
    config: LoaderConfig = loader_config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join valid transactions with products to build ``baskets_df`` and ``household_day_df``."""
    missing_tx = [
        c for c in config.required_transaction_columns if c not in transactions.columns
    ]
    if missing_tx:
        raise LoaderError(f"Bảng transactions thiếu cột bắt buộc: {missing_tx}")

    missing_prod = [
        c for c in config.required_product_columns if c not in products.columns
    ]
    if missing_prod:
        raise LoaderError(f"Bảng products thiếu cột bắt buộc: {missing_prod}")

    hh_col = config.household_col
    basket_col = config.basket_col
    day_col = config.day_col
    store_col = config.store_col
    prod_col = config.product_col
    sales_col = config.sales_col
    qty_col = config.quantity_col
    dept_col = config.department_col
    comm_col = config.commodity_col
    sub_comm_col = config.sub_commodity_col
    brand_col = config.brand_col

    if products[prod_col].duplicated().any():
        raise LoaderError(f"Bảng products bị trùng khóa {prod_col!r}")

    valid = transactions.loc[
        transactions[sales_col] > config.min_valid_sales_value
    ].copy()
    if valid.empty:
        return _empty_baskets_df(config), _empty_household_day_df(config)

    prod_cols = [prod_col, dept_col, brand_col]
    for extra_col in (comm_col, sub_comm_col):
        if extra_col in products.columns:
            prod_cols.append(extra_col)

    prod_clean = products[prod_cols].copy()
    for str_col in prod_cols[1:]:
        prod_clean[str_col] = prod_clean[str_col].fillna("").astype(str).str.strip()

    tx_keep = list(config.required_transaction_columns)
    for opt_col in (config.coupon_disc_col, config.coupon_match_disc_col):
        if opt_col in valid.columns:
            tx_keep.append(opt_col)

    lines = valid[tx_keep].merge(
        prod_clean,
        on=prod_col,
        how="left",
        validate="many_to_one",
    )
    lines[hh_col] = lines[hh_col].astype("int64")
    lines[basket_col] = lines[basket_col].astype("int64")
    lines[day_col] = lines[day_col].astype("int64")
    lines[store_col] = lines[store_col].astype("int64")
    lines[dept_col] = lines[dept_col].fillna("").astype(str)
    lines[brand_col] = lines[brand_col].fillna("").astype(str)

    # Identify gasoline lines (handles both KIOSK-GAS and GASOLINE-REG UNLEADED under MISC SALES TRAN)
    is_gas = lines[dept_col].isin(config.gas_departments)
    if comm_col in lines.columns:
        is_gas = is_gas | lines[comm_col].fillna("").isin(config.gas_commodities)
    if sub_comm_col in lines.columns:
        is_gas = is_gas | lines[sub_comm_col].fillna("").isin(config.gas_sub_commodities)

    is_perishable = lines[dept_col].isin(config.perishable_departments)
    is_private = (lines[brand_col] == config.private_brand_value) & (~is_gas)

    has_line_coupon = pd.Series(False, index=lines.index)
    coupon_amount = pd.Series(0.0, index=lines.index)
    for disc_col in (config.coupon_disc_col, config.coupon_match_disc_col):
        if disc_col in lines.columns:
            disc = lines[disc_col].fillna(0.0).astype("float64")
            has_line_coupon = has_line_coupon | (disc < config.discount_threshold)
            # Discounts are stored as negative numbers; keep the saving as a positive amount.
            coupon_amount = coupon_amount + (-disc).clip(lower=0.0)

    # Normalize item units so gasoline volume (thousandths of gallons) counts per fill-up line
    raw_qty = lines[qty_col].fillna(0).astype("int64")
    lines["_item_units"] = np.where(is_gas, config.gas_line_item_count, raw_qty)
    lines["_perishable_spend"] = np.where(is_perishable, lines[sales_col], 0.0)
    lines["_private_spend"] = np.where(is_private, lines[sales_col], 0.0)
    lines["_is_perishable"] = is_perishable
    lines["_is_gas"] = is_gas
    lines["_used_coupon"] = has_line_coupon
    lines["_coupon_discount"] = coupon_amount
    lines["_valid_dept"] = lines[dept_col].where(lines[dept_col] != "", pd.NA)

    # 1. Distinct shopping days per household -> inter_shopping_day_gap
    shopping_days = (
        lines[[hh_col, day_col]]
        .drop_duplicates()
        .sort_values([hh_col, day_col], ignore_index=True)
    )
    shopping_days["inter_shopping_day_gap"] = (
        shopping_days.groupby(hh_col)[day_col].diff().astype("float64")
    )

    # 2. Aggregate to basket grain and join inter_shopping_day_gap by (household_key, DAY)
    baskets_df = (
        lines.groupby([hh_col, basket_col, day_col], sort=True, as_index=False)
        .agg(
            STORE_ID=(store_col, "first"),
            basket_spend=(sales_col, "sum"),
            basket_items=("_item_units", "sum"),
            n_departments=("_valid_dept", "nunique"),
            has_perishable=("_is_perishable", "any"),
            perishable_spend=("_perishable_spend", "sum"),
            private_spend=("_private_spend", "sum"),
            is_gas_only=("_is_gas", "all"),
            used_coupon=("_used_coupon", "any"),
            coupon_discount=("_coupon_discount", "sum"),
        )
        .merge(
            shopping_days[[hh_col, day_col, "inter_shopping_day_gap"]],
            on=[hh_col, day_col],
            how="left",
            validate="many_to_one",
        )
    )

    baskets_df["basket_spend"] = baskets_df["basket_spend"].astype("float64")
    baskets_df["basket_items"] = baskets_df["basket_items"].astype("int64")
    baskets_df["n_departments"] = baskets_df["n_departments"].astype("int64")
    baskets_df["has_perishable"] = baskets_df["has_perishable"].astype(bool)
    baskets_df["perishable_spend"] = baskets_df["perishable_spend"].astype("float64")
    baskets_df["private_spend"] = baskets_df["private_spend"].astype("float64")
    baskets_df["is_gas_only"] = baskets_df["is_gas_only"].astype(bool)
    baskets_df["used_coupon"] = baskets_df["used_coupon"].astype(bool)
    baskets_df["coupon_discount"] = baskets_df["coupon_discount"].astype("float64")

    baskets_df = (
        baskets_df[list(config.baskets_columns)]
        .sort_values([hh_col, day_col, basket_col], ignore_index=True)
    )

    # 3. Build household_day_df: distinct (household_key, DAY, DEPARTMENT)
    household_day_df = (
        lines.loc[lines[dept_col] != "", [hh_col, day_col, dept_col]]
        .drop_duplicates()
        .sort_values([hh_col, day_col, dept_col], ignore_index=True)
    )
    household_day_df = household_day_df[list(config.household_day_columns)]

    return baskets_df, household_day_df


def save_processed_tables(
    baskets_df: pd.DataFrame,
    household_day_df: pd.DataFrame,
    output_dir: str | Path = Path("data/processed"),
    config: LoaderConfig = loader_config,
) -> tuple[Path, Path]:
    """Write ``baskets_df`` and ``household_day_df`` Parquet files into ``output_dir``."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    baskets_path = out_path / config.baskets_output_filename
    hh_day_path = out_path / config.household_day_output_filename

    baskets_df.to_parquet(baskets_path, index=False, compression="zstd")
    household_day_df.to_parquet(hh_day_path, index=False, compression="zstd")

    logger.info(
        "Saved baskets_df (%s rows) -> %s and household_day_df (%s rows) -> %s",
        f"{len(baskets_df):,}",
        baskets_path,
        f"{len(household_day_df):,}",
        hh_day_path,
    )
    return baskets_path, hh_day_path


def build_and_save_processed_tables(
    raw_dir: str | Path = Path("data/raw/Dunnhumby"),
    output_dir: str | Path = Path("data/processed"),
    config: LoaderConfig = loader_config,
) -> tuple[Path, Path]:
    """Load raw Dunnhumby CSVs, build ``baskets_df`` & ``household_day_df``, and save to Parquet."""
    raw_path = Path(raw_dir)
    transactions = read_csv(
        raw_path / config.transaction_filename,
        spec=TRANSACTION_SPEC,
    )
    products = read_csv(
        raw_path / config.product_filename,
        spec=PRODUCT_SPEC,
    )
    baskets_df, household_day_df = build_baskets_and_household_days(
        transactions,
        products,
        config=config,
    )
    return save_processed_tables(
        baskets_df,
        household_day_df,
        output_dir=output_dir,
        config=config,
    )


def load_processed_tables(
    processed_dir: str | Path = Path("data/processed"),
    config: LoaderConfig = loader_config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read prebuilt ``baskets_df`` and ``household_day_df`` from ``processed_dir``."""
    proc_path = Path(processed_dir)
    baskets_path = proc_path / config.baskets_output_filename
    hh_day_path = proc_path / config.household_day_output_filename
    if not baskets_path.is_file():
        raise FileNotFoundError(baskets_path)
    if not hh_day_path.is_file():
        raise FileNotFoundError(hh_day_path)
    return pd.read_parquet(baskets_path), pd.read_parquet(hh_day_path)


def load_household_tables(
    raw_dir: str | Path = Path("data/raw/Dunnhumby"),
    config: LoaderConfig = loader_config,
) -> HouseholdTables:
    """Read raw ``hh_demographic``, ``campaign_table``, ``campaign_desc`` and ``coupon_redempt``."""
    raw_path = Path(raw_dir)
    return HouseholdTables(
        demographics=read_csv(raw_path / config.demographic_filename, spec=DEMOGRAPHIC_SPEC),
        campaign_table=read_csv(
            raw_path / config.campaign_table_filename, spec=CAMPAIGN_TABLE_SPEC
        ),
        campaign_desc=read_csv(raw_path / config.campaign_desc_filename, spec=CAMPAIGN_DESC_SPEC),
        coupon_redempt=read_csv(
            raw_path / config.coupon_redempt_filename, spec=COUPON_REDEMPT_SPEC
        ),
    )


def join_baskets_to_labels(
    baskets_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    lookback_days: int | None = None,
    config: LoaderConfig = loader_config,
) -> pd.DataFrame:
    """Join ``baskets_df`` onto ``labels_df`` bounded strictly to ``DAY < cutoff_day``.

    When ``lookback_days`` is ``None`` (default), all historical baskets from the
    household's ``first_purchase_day`` up to ``cutoff_day - 1`` are included.
    When ``lookback_days`` is provided, baskets are additionally restricted to
    ``DAY >= cutoff_day - lookback_days``.
    """
    return _join_history_to_labels(
        history_df=baskets_df,
        labels_df=labels_df,
        required_history_cols=config.baskets_columns,
        sort_tail_cols=[config.day_col, config.basket_col],
        lookback_days=lookback_days,
        config=config,
    )


def join_household_days_to_labels(
    household_day_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    lookback_days: int | None = None,
    config: LoaderConfig = loader_config,
) -> pd.DataFrame:
    """Join ``household_day_df`` onto ``labels_df`` bounded strictly to ``DAY < cutoff_day``."""
    return _join_history_to_labels(
        history_df=household_day_df,
        labels_df=labels_df,
        required_history_cols=config.household_day_columns,
        sort_tail_cols=[config.day_col, config.department_col],
        lookback_days=lookback_days,
        config=config,
    )


def _join_history_to_labels(
    history_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    required_history_cols: tuple[str, ...],
    sort_tail_cols: list[str],
    lookback_days: int | None,
    config: LoaderConfig,
) -> pd.DataFrame:
    hh_col = config.household_col
    day_col = config.day_col
    cutoff_col = config.cutoff_col

    missing_hist = [c for c in required_history_cols if c not in history_df.columns]
    if missing_hist:
        raise LoaderError(f"Bảng lịch sử thiếu cột bắt buộc: {missing_hist}")

    req_label_cols = (hh_col, cutoff_col)
    missing_lbl = [c for c in req_label_cols if c not in labels_df.columns]
    if missing_lbl:
        raise LoaderError(f"Bảng labels thiếu cột khóa bắt buộc: {missing_lbl}")

    if lookback_days is not None and (
        not isinstance(lookback_days, (int, np.integer)) or lookback_days <= 0
    ):
        raise LoaderError(f"lookback_days phải là số nguyên dương hoặc None, nhận {lookback_days!r}")

    if labels_df.duplicated([hh_col, cutoff_col]).any():
        raise LoaderError(f"Bảng labels bị trùng khóa ({hh_col}, {cutoff_col})")

    label_cols = list(labels_df.columns)
    extra_hist_cols = [c for c in history_df.columns if c not in set(label_cols)]
    out_cols = label_cols + extra_hist_cols

    if labels_df.empty or history_df.empty:
        return pd.DataFrame(columns=out_cols)

    # Pre-sort history by DAY so each cutoff slice uses fast binary search (searchsorted)
    hist_sorted = history_df.sort_values(day_col, kind="mergesort").reset_index(drop=True)
    days_arr = hist_sorted[day_col].to_numpy()

    parts: list[pd.DataFrame] = []
    for cutoff_val, lbl_slice in labels_df.groupby(cutoff_col, sort=True):
        c = int(cutoff_val)
        hi_idx = int(np.searchsorted(days_arr, c, side="left"))
        if hi_idx == 0:
            continue

        if lookback_days is None:
            lo_idx = 0
        else:
            min_day = c - int(lookback_days)
            lo_idx = int(np.searchsorted(days_arr, min_day, side="left"))
            if lo_idx >= hi_idx:
                continue

        hist_window = hist_sorted.iloc[lo_idx:hi_idx]
        merged = lbl_slice.merge(
            hist_window,
            on=hh_col,
            how="inner",
            validate="one_to_many",
        )
        if not merged.empty:
            parts.append(merged[out_cols])

    if not parts:
        return pd.DataFrame(columns=out_cols)

    combined = pd.concat(parts, ignore_index=True)
    return combined.sort_values(
        [hh_col, cutoff_col, *sort_tail_cols],
        ignore_index=True,
    )


def _empty_baskets_df(config: LoaderConfig) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "household_key": pd.Series(dtype="int64"),
            "BASKET_ID": pd.Series(dtype="int64"),
            "DAY": pd.Series(dtype="int64"),
            "STORE_ID": pd.Series(dtype="int64"),
            "inter_shopping_day_gap": pd.Series(dtype="float64"),
            "basket_spend": pd.Series(dtype="float64"),
            "basket_items": pd.Series(dtype="int64"),
            "n_departments": pd.Series(dtype="int64"),
            "has_perishable": pd.Series(dtype="bool"),
            "perishable_spend": pd.Series(dtype="float64"),
            "private_spend": pd.Series(dtype="float64"),
            "is_gas_only": pd.Series(dtype="bool"),
            "used_coupon": pd.Series(dtype="bool"),
            "coupon_discount": pd.Series(dtype="float64"),
        }
    )[list(config.baskets_columns)]


def _empty_household_day_df(config: LoaderConfig) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "household_key": pd.Series(dtype="int64"),
            "DAY": pd.Series(dtype="int64"),
            "DEPARTMENT": pd.Series(dtype="str"),
        }
    )[list(config.household_day_columns)]
