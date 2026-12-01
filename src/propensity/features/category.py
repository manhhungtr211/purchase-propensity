"""Category and commodity feature extraction and profiling across temporal cutoffs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from propensity.data.purchases import valid_purchase_lines


@dataclass(frozen=True)
class CategoryConfig:
    """Configuration for category, commodity staple definitions, and department flags."""

    non_merch_departments: tuple[str, ...] = (
        "KIOSK-GAS",
        "MISC. TRANS.",
        "MISC SALES TRAN",
        "COUP/STR & MFG",
        "",
    )
    fuel_departments: tuple[str, ...] = ("KIOSK-GAS",)
    private_brand_value: str = "Private"
    staple_max_day: int = 139  # Dùng DAY ≤ 139 để định nghĩa thiết yếu và chọn department cho Q3e
    min_buyers: int = 30
    min_penetration: float = 0.50  # Gợi ý, chỉnh tối đa 1 lần sau khi xem scatter
    max_median_gap: float = 14.0
    dept_flag_penetration: tuple[float, float] = (0.20, 0.90)  # Khoảng penetration để chọn department cho Q3e


def merch_lines(
    tx: pd.DataFrame,
    product: pd.DataFrame,
    cfg: CategoryConfig | None = None,
) -> pd.DataFrame:
    """Enrich valid transaction lines with product metadata and merchandise/fuel/private flags.

    Lines with missing or unmatched PRODUCT_ID are marked as is_merch=False.
    """
    if cfg is None:
        cfg = CategoryConfig()

    valid = valid_purchase_lines(tx)

    req_prod_cols = {"PRODUCT_ID", "DEPARTMENT", "COMMODITY_DESC", "BRAND"}
    missing_prod = req_prod_cols - set(product.columns)
    if missing_prod:
        raise ValueError(f"Bảng product thiếu các cột: {missing_prod}")

    prod = product[["PRODUCT_ID", "DEPARTMENT", "COMMODITY_DESC", "BRAND"]].copy()
    prod["DEPARTMENT"] = prod["DEPARTMENT"].fillna("").astype(str).str.strip()
    prod["COMMODITY_DESC"] = prod["COMMODITY_DESC"].fillna("UNKNOWN").astype(str).str.strip()
    prod["BRAND"] = prod["BRAND"].fillna("UNKNOWN").astype(str).str.strip()

    merged = valid.merge(prod, on="PRODUCT_ID", how="left")

    unmatched_mask = merged["DEPARTMENT"].isna()
    n_unmatched_ids = int(merged.loc[unmatched_mask, "PRODUCT_ID"].nunique())
    if n_unmatched_ids > 0:
        print(f"Số PRODUCT_ID không khớp trong product.csv: {n_unmatched_ids:,}")

    merged["DEPARTMENT"] = merged["DEPARTMENT"].fillna("").astype(str)
    merged["COMMODITY_DESC"] = merged["COMMODITY_DESC"].fillna("UNKNOWN").astype(str)
    merged["BRAND"] = merged["BRAND"].fillna("UNKNOWN").astype(str)

    merged["is_fuel"] = merged["DEPARTMENT"].isin(cfg.fuel_departments)
    merged["is_merch"] = (~merged["DEPARTMENT"].isin(cfg.non_merch_departments)) & (~unmatched_mask)
    merged["is_private"] = (merged["BRAND"] == cfg.private_brand_value) & merged["is_merch"]

    # Promotion and discount fields
    retail_disc = merged["RETAIL_DISC"] if "RETAIL_DISC" in merged.columns else 0.0
    coupon_disc = merged["COUPON_DISC"] if "COUPON_DISC" in merged.columns else 0.0
    coupon_match = merged["COUPON_MATCH_DISC"] if "COUPON_MATCH_DISC" in merged.columns else 0.0

    # In Dunnhumby, discounts are negative numbers, so subtracting adds back the discount value
    merged["gross"] = merged["SALES_VALUE"] - retail_disc - coupon_match
    merged["is_promo"] = retail_disc < 0
    merged["has_coupon"] = coupon_disc < 0

    return merged


def department_summary(
    lines: pd.DataFrame,
    cfg: CategoryConfig | None = None,
) -> pd.DataFrame:
    """Summarize merchandise departments by spend share, Pareto accumulation, and penetration."""
    if cfg is None:
        cfg = CategoryConfig()

    merch = lines[lines["is_merch"]].copy()
    total_merch_spend = float(merch["SALES_VALUE"].sum())
    total_merch_hh = int(merch["household_key"].nunique())

    early = merch[merch["DAY"] <= cfg.staple_max_day]
    total_early_hh = int(early["household_key"].nunique()) if not early.empty else 0

    records: list[dict[str, Any]] = []
    for dept, grp in merch.groupby("DEPARTMENT"):
        spend = float(grp["SALES_VALUE"].sum())
        spend_share = spend / total_merch_spend if total_merch_spend > 0 else 0.0
        n_buyers = int(grp["household_key"].nunique())
        penetration = n_buyers / total_merch_hh if total_merch_hh > 0 else 0.0

        early_grp = early[early["DEPARTMENT"] == dept]
        n_buyers_early = int(early_grp["household_key"].nunique()) if not early_grp.empty else 0
        penetration_early = n_buyers_early / total_early_hh if total_early_hh > 0 else 0.0

        records.append(
            {
                "department": dept,
                "spend": spend,
                "spend_share": spend_share,
                "penetration": penetration,
                "penetration_early": penetration_early,
            }
        )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("spend_share", ascending=False).reset_index(drop=True)
        df["cum_spend_share"] = df["spend_share"].cumsum()
    else:
        df["cum_spend_share"] = pd.Series(dtype="float64")

    return df


