"""Descriptive analysis and aggregations for promotions and marketing campaigns."""

from __future__ import annotations

from typing import Any
import pandas as pd


def department_promo_summary(lines: pd.DataFrame) -> pd.DataFrame:
    """Summarize promotion spend share, discount depth, and coupon usage by department."""
    sub = lines[lines["is_merch"]].copy()
    if sub.empty:
        return pd.DataFrame(
            columns=[
                "department",
                "spend",
                "spend_share",
                "promo_spend_share",
                "discount_depth",
                "coupon_disc_share",
            ]
        )

    total_merch_spend = float(sub["SALES_VALUE"].sum())

    records: list[dict[str, Any]] = []
    for dept, grp in sub.groupby("DEPARTMENT"):
        spend = float(grp["SALES_VALUE"].sum())
        spend_share = spend / total_merch_spend if total_merch_spend > 0 else 0.0

        promo_spend = float(grp.loc[grp["is_promo"], "SALES_VALUE"].sum())
        promo_share = promo_spend / spend if spend > 0 else 0.0

        gross = float(grp["gross"].sum())
        retail_disc = float((-grp["RETAIL_DISC"]).sum())
        coupon_disc = float((-grp["COUPON_DISC"]).sum())

        depth = retail_disc / gross if gross > 0 else 0.0
        coupon_share = coupon_disc / gross if gross > 0 else 0.0

        records.append(
            {
                "department": dept,
                "spend": spend,
                "spend_share": spend_share,
                "promo_spend_share": promo_share,
                "discount_depth": depth,
                "coupon_disc_share": coupon_share,
            }
        )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("promo_spend_share", ascending=False).reset_index(drop=True)
    return df


