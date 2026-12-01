"""Temporal purchase dynamics, trend, lapse ratios, and weekly cutoff activity."""

from __future__ import annotations

import pandas as pd



def weekly_activity(lines: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transaction activity by calendar week (WEEK_NO).

    Parameters
    ----------
    lines : pd.DataFrame
        Transaction lines containing WEEK_NO, household_key, BASKET_ID, DAY.

    Returns
    -------
    pd.DataFrame
        Columns: WEEK_NO, active_hh, n_baskets, baskets_per_active_hh, min_day, max_day.
    """
    req_cols = {"WEEK_NO", "household_key", "BASKET_ID", "DAY"}
    missing = req_cols - set(lines.columns)
    if missing:
        raise ValueError(f"Bảng lines thiếu các cột: {missing}")

    grouped = (
        lines.groupby("WEEK_NO", as_index=False)
        .agg(
            active_hh=("household_key", "nunique"),
            n_baskets=("BASKET_ID", "nunique"),
            min_day=("DAY", "min"),
            max_day=("DAY", "max"),
        )
        .sort_values("WEEK_NO")
        .reset_index(drop=True)
    )

    grouped["baskets_per_active_hh"] = grouped["n_baskets"] / grouped["active_hh"]
    cols = ["WEEK_NO", "active_hh", "n_baskets", "baskets_per_active_hh", "min_day", "max_day"]
    return grouped[cols]


