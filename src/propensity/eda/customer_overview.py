"""Customer-level behavioral overview: frequency, monetary, and cadence metrics."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from propensity.data.purchases import valid_purchase_lines

_REQUIRED_COLUMNS: Final = (
    "household_key",
    "BASKET_ID",
    "DAY",
    "SALES_VALUE",
)

METRIC_COLUMNS: Final[tuple[str, ...]] = (
    "F",
    "spend_per_week",
    "spend_per_trip",
    "median_ipt",
    "cv_ipt",
    "total_spend",
    "n_purchase_days",
    "n_trips",
    "span_days",
)


class CustomerOverviewError(ValueError):
    """Raised when customer overview processing encounters invalid data or schema."""


def build_purchase_days(transactions: pd.DataFrame) -> pd.DataFrame:
    """Extract distinct purchase days per household with daily trips, spend, and gap.

    Parameters
    ----------
    transactions : pd.DataFrame
        Raw transaction log containing household_key, BASKET_ID, DAY, and SALES_VALUE.

    Returns
    -------
    pd.DataFrame
        One record per household x distinct purchase day with columns:
        - household_key: Unique household identifier
        - DAY: Distinct purchase day (int)
        - n_trips_day: Distinct checkout baskets on that day (int)
        - spend_day: Sum of valid sales value on that day (float)
        - gap: Days since previous purchase day (float, NaN for first day)
    """
    missing = [col for col in _REQUIRED_COLUMNS if col not in transactions.columns]
    if missing:
        raise CustomerOverviewError(f"Thiếu các cột giao dịch bắt buộc: {missing}")

    valid = valid_purchase_lines(transactions)
    if valid.empty:
        raise CustomerOverviewError("Không có dòng giao dịch hợp lệ để tổng hợp")

    pdays = (
        valid.groupby(["household_key", "DAY"], as_index=False)
        .agg(
            n_trips_day=("BASKET_ID", "nunique"),
            spend_day=("SALES_VALUE", "sum"),
        )
        .sort_values(["household_key", "DAY"])
        .reset_index(drop=True)
    )
    pdays["gap"] = pdays.groupby("household_key")["DAY"].diff()
    return pdays


def build_household_summary(transactions: pd.DataFrame) -> pd.DataFrame:
    """Build a customer-level summary table with F, M, and IPT cadence metrics.

    Parameters
    ----------
    transactions : pd.DataFrame
        Raw transaction log containing household_key, BASKET_ID, DAY, and SALES_VALUE.

    Returns
    -------
    pd.DataFrame
        One record per household with the following columns:
        - household_key: Unique household identifier
        - first_day, last_day: First and last valid purchase day
        - n_purchase_days: Distinct purchase days
        - n_trips: Distinct checkout baskets
        - total_spend: Sum of valid sales value
        - span_days: Active span (last_day - first_day + 1)
        - F: Purchase frequency (n_purchase_days / (span_days / 7))
        - spend_per_week: Monetary velocity (total_spend / (span_days / 7))
        - spend_per_trip: Basket monetary depth (total_spend / n_trips)
        - median_ipt: Median inter-purchase gap (null if n_purchase_days < 2)
        - cv_ipt: Coefficient of variation of IPT (null if n_purchase_days < 3)
        - short_span: Flag indicating span_days < 28
    """
    pdays = build_purchase_days(transactions)

    # 1. Base aggregations per household
    hh_agg = (
        pdays.groupby("household_key", as_index=False)
        .agg(
            first_day=("DAY", "min"),
            last_day=("DAY", "max"),
            n_purchase_days=("DAY", "count"),
            n_trips=("n_trips_day", "sum"),
            total_spend=("spend_day", "sum"),
        )
        .sort_values("household_key")
        .reset_index(drop=True)
    )

    # 2. Span, Frequency, and Monetary calculations
    hh_agg["span_days"] = hh_agg["last_day"] - hh_agg["first_day"] + 1
    weeks = hh_agg["span_days"] / 7.0
    hh_agg["F"] = hh_agg["n_purchase_days"] / weeks
    hh_agg["spend_per_week"] = hh_agg["total_spend"] / weeks
    hh_agg["spend_per_trip"] = hh_agg["total_spend"] / hh_agg["n_trips"]
    hh_agg["short_span"] = hh_agg["span_days"] < 28

    # 3. Inter-Purchase Time (IPT) and Regularity (CV)
    gaps = pdays.dropna(subset=["gap"])
    if not gaps.empty:
        ipt_stats = (
            gaps.groupby("household_key")["gap"]
            .agg(
                median_ipt="median",
                mean_ipt="mean",
                std_ipt=lambda s: s.std(ddof=1) if len(s) >= 2 else np.nan,
            )
            .reset_index()
        )
        ipt_stats["cv_ipt"] = np.where(
            (ipt_stats["mean_ipt"] > 0) & ipt_stats["std_ipt"].notna(),
            ipt_stats["std_ipt"] / ipt_stats["mean_ipt"],
            np.nan,
        )
        summary = hh_agg.merge(
            ipt_stats[["household_key", "median_ipt", "cv_ipt"]],
            on="household_key",
            how="left",
        )
    else:
        summary = hh_agg.copy()
        summary["median_ipt"] = np.nan
        summary["cv_ipt"] = np.nan

    # Order columns as specified
    ordered_cols = [
        "household_key",
        "first_day",
        "last_day",
        "n_purchase_days",
        "n_trips",
        "total_spend",
        "span_days",
        "F",
        "spend_per_week",
        "spend_per_trip",
        "median_ipt",
        "cv_ipt",
        "short_span",
    ]
    return summary[ordered_cols].copy()


