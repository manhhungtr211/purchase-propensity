"""Leakage-safe customer-to-label relationship analytics across temporal cutoffs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from propensity.data.purchases import valid_purchase_lines


class CustomerLabelRelationError(ValueError):
    """Raised when panel data or parameters are invalid."""


@dataclass(frozen=True)
class CustomerLabelConfig:
    """Configuration for cutoff grid, horizon, and binning thresholds."""

    first_cutoff_day: int = 140
    last_cutoff_day: int = 700
    cutoff_step_days: int = 7
    horizon_days: int = 7
    min_tenure_days: int = 28
    # Ghi chú thiết kế: Tạm giữ 4 bin Recency (1–7, 8–14, 15–30, 31+) để khớp với các kết quả
    # phân tầng sơ bộ đã chạy; lưới chuẩn 5 bin (1–3, 4–7, 8–14, 15–30, 31+) sẽ được cập nhật
    # ở giai đoạn Feature Store toàn diện.
    recency_bins: tuple[float, ...] = (0.0, 7.0, 14.0, 30.0, float("inf"))
    recency_labels: tuple[str, ...] = ("1–7", "8–14", "15–30", "31+")
    n_f_quantiles: int = 5
    n_spend_quantiles: int = 5

    @property
    def cutoff_days(self) -> tuple[int, ...]:
        """Return evenly spaced cutoffs."""
        return tuple(
            range(
                self.first_cutoff_day,
                self.last_cutoff_day + 1,
                self.cutoff_step_days,
            )
        )


def _wilson_score_interval(
    k: int, n: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Calculate Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    # z = 1.95996 for 95% confidence
    z = 1.9599639845400542 if math.isclose(confidence, 0.95, rel_tol=1e-3) else 1.96
    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    margin = (
        z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n) / denom
    )
    return (max(0.0, center - margin), min(1.0, center + margin))


def build_customer_cutoff_panel(
    transactions: pd.DataFrame,
    config: CustomerLabelConfig | None = None,
) -> pd.DataFrame:
    """Construct an as-of household-cutoff panel with strictly pre-cutoff features.

    Features are evaluated on DAY < cutoff. Target is evaluated on [cutoff, cutoff + horizon - 1].
    """
    if config is None:
        config = CustomerLabelConfig()

    req_cols = {"household_key", "BASKET_ID", "DAY", "SALES_VALUE"}
    missing = req_cols - set(transactions.columns)
    if missing:
        raise CustomerLabelRelationError(f"Thiếu các cột giao dịch bắt buộc: {missing}")

    valid = valid_purchase_lines(transactions)
    if valid.empty:
        raise CustomerLabelRelationError("Không có giao dịch hợp lệ sau khi lọc")

    # Sort strictly for binary search
    pdays_df = (
        valid[["household_key", "DAY"]]
        .drop_duplicates()
        .sort_values(["household_key", "DAY"])
    )
    baskets_df = (
        valid.groupby(["household_key", "BASKET_ID", "DAY"], as_index=False)["SALES_VALUE"]
        .sum()
        .sort_values(["household_key", "DAY"])
    )

    # Pre-index arrays per household
    pdays_dict: dict[int, np.ndarray] = {
        h: grp["DAY"].to_numpy() for h, grp in pdays_df.groupby("household_key")
    }
    baskets_dict: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for h, grp in baskets_df.groupby("household_key"):
        b_days = grp["DAY"].to_numpy()
        b_spends = grp["SALES_VALUE"].to_numpy()
        b_spend_cumsum = np.concatenate([[0.0], np.cumsum(b_spends)])
        baskets_dict[h] = (b_days, b_spend_cumsum)

    panel_rows: list[dict[str, Any]] = []
    cutoffs = config.cutoff_days

    for c in cutoffs:
        for h, days in pdays_dict.items():
            fday = days[0]
            if fday >= c:
                # Household not yet eligible at cutoff c
                continue

            idx_c = np.searchsorted(days, c)
            if idx_c == 0:
                continue

            last_d = days[idx_c - 1]
            recency = c - last_d
            tenure = c - fday
            n_pdays = idx_c
            f_weekly = n_pdays / (tenure / 7.0)

            # Spend & trips before cutoff
            b_days, b_spend_cumsum = baskets_dict[h]
            idx_b = np.searchsorted(b_days, c)
            total_spend = b_spend_cumsum[idx_b]
            n_trips = idx_b
            spend_per_trip = total_spend / n_trips if n_trips > 0 else 0.0

            # Median IPT and lapse ratio before cutoff
            if idx_c >= 2:
                hist_days = days[:idx_c]
                gaps = np.diff(hist_days)
                median_ipt = float(np.median(gaps))
                lapse_ratio_c = float(recency / median_ipt) if median_ipt > 0 else np.nan
            else:
                median_ipt = np.nan
                lapse_ratio_c = np.nan

            # Target in [c, c + horizon_days - 1]
            idx_target_end = np.searchsorted(days, c + config.horizon_days)
            target = 1 if (idx_target_end - idx_c) > 0 else 0

            panel_rows.append(
                {
                    "household_key": h,
                    "cutoff_day": c,
                    "recency": recency,
                    "tenure": tenure,
                    "n_pdays": n_pdays,
                    "F_c": f_weekly,
                    "spend_per_trip": spend_per_trip,
                    "median_ipt": median_ipt,
                    "lapse_ratio_c": lapse_ratio_c,
                    "target": target,
                }
            )

    if not panel_rows:
        raise CustomerLabelRelationError("Không tạo được bản ghi nào cho panel")

    panel = pd.DataFrame(panel_rows)

    # 1. Recency binning
    panel["recency_bin"] = pd.cut(
        panel["recency"],
        bins=config.recency_bins,
        labels=config.recency_labels,
        right=True,
    )

    # 2. F binning (5 numeric quantile ranges for tenure >= 28, else short_history)
    mask_long = panel["tenure"] >= config.min_tenure_days
    _, f_edges = pd.qcut(
        panel.loc[mask_long, "F_c"],
        q=config.n_f_quantiles,
        retbins=True,
    )
    f_labels = [
        f"≤ {f_edges[1]:.2f}",
        f"{f_edges[1]:.2f}–{f_edges[2]:.2f}",
        f"{f_edges[2]:.2f}–{f_edges[3]:.2f}",
        f"{f_edges[3]:.2f}–{f_edges[4]:.2f}",
        f"> {f_edges[4]:.2f}",
    ]
    f_quintiles = pd.qcut(
        panel.loc[mask_long, "F_c"],
        q=config.n_f_quantiles,
        labels=f_labels,
    )
    panel["F_bin"] = "Lịch sử ngắn (<28d)"
    panel.loc[mask_long, "F_bin"] = f_quintiles.astype(str)
    all_f_categories = f_labels + ["Lịch sử ngắn (<28d)"]
    panel["F_bin"] = pd.Categorical(
        panel["F_bin"], categories=all_f_categories, ordered=True
    )

    # 3. Spend/trip binning (Quintiles)
    spend_labels = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    panel["spend_bin"] = pd.qcut(
        panel["spend_per_trip"],
        q=config.n_spend_quantiles,
        labels=spend_labels,
    )

    # 4. IPT band binning: <=7, 8-14, >14, null
    def _assign_ipt_band(val: float) -> str:
        if pd.isna(val):
            return "null"
        if val <= 7.0:
            return "≤ 7"
        elif val <= 14.0:
            return "8–14"
        else:
            return "> 14"

    panel["ipt_band_c"] = panel["median_ipt"].apply(_assign_ipt_band)
    ipt_categories = ["≤ 7", "8–14", "> 14", "null"]
    panel["ipt_band_c"] = pd.Categorical(
        panel["ipt_band_c"], categories=ipt_categories, ordered=True
    )

    return panel


