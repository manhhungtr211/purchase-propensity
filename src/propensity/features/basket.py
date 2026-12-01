"""Basket-level aggregations and point-in-time basket size features."""

from __future__ import annotations

import numpy as np
import pandas as pd



def basket_table(lines: pd.DataFrame) -> pd.DataFrame:
    """Aggregate enriched transaction lines to basket-level grain.

    Parameters
    ----------
    lines : pd.DataFrame
        Transaction lines containing household_key, BASKET_ID, DAY, SALES_VALUE,
        and optionally is_merch, is_fuel, PRODUCT_ID.

    Returns
    -------
    pd.DataFrame
        One row per basket with columns:
        - household_key
        - BASKET_ID
        - DAY
        - merch_spend
        - n_products (distinct merchandise PRODUCT_ID)
        - has_fuel (boolean)
    """
    req_cols = {"household_key", "BASKET_ID", "DAY", "SALES_VALUE"}
    missing = req_cols - set(lines.columns)
    if missing:
        raise ValueError(f"Bảng lines thiếu các cột: {missing}")

    df = lines.copy()
    if "is_merch" not in df.columns:
        df["is_merch"] = True
    if "is_fuel" not in df.columns:
        df["is_fuel"] = False
    if "PRODUCT_ID" not in df.columns:
        df["PRODUCT_ID"] = 1

    # Filter merchandise lines for spend and product count
    merch_df = df[df["is_merch"]]
    merch_agg = (
        merch_df.groupby(["household_key", "BASKET_ID", "DAY"], as_index=False)
        .agg(
            merch_spend=("SALES_VALUE", "sum"),
            n_products=("PRODUCT_ID", "nunique"),
        )
    )

    # Check fuel per basket
    fuel_agg = (
        df.groupby(["household_key", "BASKET_ID", "DAY"], as_index=False)["is_fuel"]
        .any()
        .rename(columns={"is_fuel": "has_fuel"})
    )

    # Merge together
    baskets = fuel_agg.merge(
        merch_agg,
        on=["household_key", "BASKET_ID", "DAY"],
        how="left",
    )
    baskets["merch_spend"] = baskets["merch_spend"].fillna(0.0).astype(float)
    baskets["n_products"] = baskets["n_products"].fillna(0).astype(int)
    baskets["has_fuel"] = baskets["has_fuel"].fillna(False).astype(bool)

    cols = ["household_key", "BASKET_ID", "DAY", "merch_spend", "n_products", "has_fuel"]
    return baskets[cols].sort_values(["DAY", "household_key", "BASKET_ID"]).reset_index(drop=True)


def basket_size_bands(baskets: pd.DataFrame) -> pd.DataFrame:
    """Compute basket size distribution across 5 canonical product-count bands.

    Bands:
    1–2, 3–5, 6–10, 11–20, 21+ sản phẩm.
    Only merchandise baskets (n_products >= 1) are included.

    Returns
    -------
    pd.DataFrame
        Columns: band, n_baskets, pct_baskets, total_spend, pct_spend, median_spend.
    """
    merch_baskets = baskets[baskets["n_products"] >= 1].copy()
    if merch_baskets.empty:
        return pd.DataFrame(
            columns=["band", "n_baskets", "pct_baskets", "total_spend", "pct_spend", "median_spend"]
        )

    bins = [0, 2, 5, 10, 20, np.inf]
    labels = ["1–2", "3–5", "6–10", "11–20", "21+"]

    merch_baskets["band"] = pd.cut(
        merch_baskets["n_products"],
        bins=bins,
        labels=labels,
        right=True,
    )

    total_baskets = len(merch_baskets)
    total_spend_all = merch_baskets["merch_spend"].sum()

    grouped = (
        merch_baskets.groupby("band", observed=False)
        .agg(
            n_baskets=("BASKET_ID", "count"),
            total_spend=("merch_spend", "sum"),
            median_spend=("merch_spend", "median"),
        )
        .reset_index()
    )

    grouped["pct_baskets"] = grouped["n_baskets"] / total_baskets
    grouped["pct_spend"] = grouped["total_spend"] / total_spend_all if total_spend_all > 0 else 0.0
    grouped["band"] = pd.Categorical(grouped["band"], categories=labels, ordered=True)
    grouped = grouped.sort_values("band").reset_index(drop=True)

    cols = ["band", "n_baskets", "pct_baskets", "total_spend", "pct_spend", "median_spend"]
    return grouped[cols]


