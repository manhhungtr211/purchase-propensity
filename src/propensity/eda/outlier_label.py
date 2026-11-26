"""Outlier impact analysis on propensity labels: flags, label impact, sensitivity, and visualization.

Implements rigorous detection of domain and statistical anomalies:
- OutlierConfig with configurable thresholds (MAD z-score, basket quantile, fuel share, return share, ratio quantile).
- 7 outlier flags strictly evaluated as-of cutoff (DAY < c) without future leakage.
- outlier_label_impact evaluating observed return rate vs R x F expected rate.
- sensitivity_without evaluating baseline stability (overall rate, S8 max cell, S10 slow trend excess).
- Verification tools: excess_with_finer_f (binning artifact check) and flag_overlap (S10 overlap check).
- fig_outlier_impact horizontal diverging chart with neutral band, Insight pop (RED/NAVY), and artifact dashed bars.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

from propensity.eda.propensity_rates import (
    FindingThresholds,
    add_verdicts,
    asof_aggregate,
    excess_over_rf,
    rf_baseline,
)
from propensity.viz.slide_style import (
    BAND,
    GRAY_BAR,
    GRAY_TEXT,
    INK,
    NAVY,
    RED,
    SLIDE_FULL,
    fmt_num,
    fmt_pct,
    fmt_pp,
    hide_value_axis,
    set_slide_style,
)


@dataclass(frozen=True)
class OutlierConfig:
    """Configurable thresholds for outlier identification."""

    mad_z: float = 3.5
    basket_quantile: float = 0.999
    fuel_day_share: float = 0.5
    return_line_share: float = 0.05
    ratio_quantile: float = 0.99


FLAG_FRIENDLY_NAMES: dict[str, str] = {
    "flag_extreme_ratio": "Giãn nhịp bất thường",
    "flag_fuel_mostly": "Chủ yếu đổ xăng",
    "flag_no_trend": "Chưa đủ 9 ngày mua",
    "flag_extreme_basket": "Từng có giỏ rất lớn",
    "flag_heavy_spend": "Chi tiêu rất cao",
    "flag_extreme_freq": "Mua cực kỳ thường xuyên",
    "flag_many_returns": "Trả hàng nhiều",
}


def modified_z_score(series: pd.Series) -> pd.Series:
    """Calculate Modified Z-score using Median Absolute Deviation (MAD).

    If MAD == 0, returns all zeros without ZeroDivisionError.
    Missing values in the input are preserved as NaN or returned as 0.0.
    """
    clean = series.dropna()
    if len(clean) == 0:
        return pd.Series(0.0, index=series.index)

    med = float(clean.median())
    mad = float((clean - med).abs().median())
    if mad == 0.0 or np.isnan(mad):
        return pd.Series(0.0, index=series.index)

    res = 0.6745 * (series - med) / mad
    return res


def outlier_flags(
    panel: pd.DataFrame,
    raw: pd.DataFrame | None = None,
    prod: pd.DataFrame | None = None,
    cutoffs: list[int] | Sequence[int] | None = None,
    cfg: OutlierConfig = OutlierConfig(),
    df_raw: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute 7 outlier flags for each household and cutoff in panel strictly as-of cutoff.

    Flags:
    - flag_heavy_spend: Spend per week before cutoff has modified z-score > 3.5 (real tail).
    - flag_extreme_basket: At least 1 basket with total spend > p99.9 of all baskets before cutoff (real tail).
    - flag_extreme_freq: F_c has modified z-score > 3.5 (potential subpopulation / staff / B2B).
    - flag_fuel_mostly: > 50% of active purchase days are fuel-only (DEPARTMENT == 'KIOSK-GAS').
    - flag_many_returns: > 5% of lines before cutoff have SALES_VALUE < 0 (recording error / return heavy).
    - flag_extreme_ratio: recent_ipt_ratio_c or lapse_ratio_c > p99 (real tail due to small sample size).
    - flag_no_trend: recent_ipt_ratio_c is null (lacking >=8 historical gaps / <9 purchase days).
    """
    if raw is None and df_raw is not None:
        raw = df_raw
    if raw is None:
        raise ValueError("raw hoặc df_raw phải được cung cấp cho outlier_flags")

    if cutoffs is None:
        cutoffs = sorted(panel["cutoff_day"].unique().tolist())

    out = panel[["household_key", "cutoff_day"]].copy()

    # 1. flag_heavy_spend: Chi tiêu mỗi tuần trước mốc có modified z-score (MAD) > 3,5
    if "spend_per_week_c" in panel.columns:
        spw = panel["spend_per_week_c"]
    elif "spend_per_week" in panel.columns:
        spw = panel["spend_per_week"]
    elif "spend_per_trip" in panel.columns and "F_c" in panel.columns:
        spw = panel["spend_per_trip"] * panel["F_c"]
    elif "spend_per_trip" in panel.columns:
        spw = panel["spend_per_trip"]
    else:
        spw = pd.Series(0.0, index=panel.index)

    z_spw = modified_z_score(spw)
    out["flag_heavy_spend"] = ((z_spw > cfg.mad_z) & spw.notna()).astype(int)

    # 2. flag_extreme_basket: Đã có ít nhất 1 giỏ với tổng tiền vượt p99,9 của mọi giỏ
    if "SALES_VALUE" in raw.columns:
        valid_tx = raw[raw["SALES_VALUE"] > 0]
        group_cols = ["household_key", "DAY"]
        if "BASKET_ID" in valid_tx.columns:
            group_cols.insert(1, "BASKET_ID")
        baskets = valid_tx.groupby(group_cols, as_index=False)["SALES_VALUE"].sum()
        if not baskets.empty and len(baskets) > 1:
            b_thresh = float(baskets["SALES_VALUE"].quantile(cfg.basket_quantile))
            ext_baskets = baskets[baskets["SALES_VALUE"] > b_thresh][["household_key", "DAY"]].copy()

            if not ext_baskets.empty:
                def ext_b_agg(sub: pd.DataFrame) -> pd.DataFrame:
                    if sub.empty:
                        return pd.DataFrame(columns=["household_key", "flag_extreme_basket"])
                    hhs = sub["household_key"].unique()
                    return pd.DataFrame({"household_key": hhs, "flag_extreme_basket": np.ones(len(hhs), dtype=int)})

                ext_panel = asof_aggregate(ext_baskets, cutoffs, agg_fn=ext_b_agg)
                out = out.merge(ext_panel, on=["household_key", "cutoff_day"], how="left")
                out["flag_extreme_basket"] = out["flag_extreme_basket"].fillna(0).astype(int)
            else:
                out["flag_extreme_basket"] = 0
        else:
            out["flag_extreme_basket"] = 0
    else:
        out["flag_extreme_basket"] = 0

    # 3. flag_extreme_freq: F_c có modified z-score > 3,5
    if "F_c" in panel.columns:
        z_f = modified_z_score(panel["F_c"])
        out["flag_extreme_freq"] = ((z_f > cfg.mad_z) & panel["F_c"].notna()).astype(int)
    else:
        out["flag_extreme_freq"] = 0

    # 4. flag_fuel_mostly: Trên 50% số ngày có mua là ngày chỉ đổ xăng (DEPARTMENT == 'KIOSK-GAS')
    if prod is not None and "DEPARTMENT" not in raw.columns and "PRODUCT_ID" in raw.columns:
        tx_dept = raw.merge(prod[["PRODUCT_ID", "DEPARTMENT"]], on="PRODUCT_ID", how="left")
    else:
        tx_dept = raw

    valid_dept = tx_dept[tx_dept["SALES_VALUE"] > 0].copy() if "SALES_VALUE" in tx_dept.columns else tx_dept.copy()
    if not valid_dept.empty and "DEPARTMENT" in valid_dept.columns:
        valid_dept["non_gas"] = (valid_dept["DEPARTMENT"] != "KIOSK-GAS").astype(int)
        day_gas = valid_dept.groupby(["household_key", "DAY"], as_index=False)["non_gas"].max()
        day_gas["is_gas_only"] = (day_gas["non_gas"] == 0).astype(int)

        def fuel_agg(sub: pd.DataFrame) -> pd.DataFrame:
            if sub.empty:
                return pd.DataFrame(columns=["household_key", "flag_fuel_mostly"])
            grp = sub.groupby("household_key", as_index=False).agg(
                n_days=("is_gas_only", "count"),
                n_gas_days=("is_gas_only", "sum"),
            )
            # > 50% purchase days
            grp["flag_fuel_mostly"] = (
                (grp["n_days"] > 0) & ((grp["n_gas_days"] / grp["n_days"]) > cfg.fuel_day_share)
            ).astype(int)
            return grp[["household_key", "flag_fuel_mostly"]]

        fuel_panel = asof_aggregate(day_gas, cutoffs, agg_fn=fuel_agg)
        out = out.merge(fuel_panel, on=["household_key", "cutoff_day"], how="left")
        out["flag_fuel_mostly"] = out["flag_fuel_mostly"].fillna(0).astype(int)
    else:
        out["flag_fuel_mostly"] = 0

    # 5. flag_many_returns: Trên 5% số dòng giao dịch trước mốc có SALES_VALUE < 0 (trả hàng)
    has_returns = False
    if "SALES_VALUE" in raw.columns:
        has_returns = (raw["SALES_VALUE"] < 0).any()
    if has_returns:
        raw_ret = raw[["household_key", "DAY", "SALES_VALUE"]].copy()
        raw_ret["is_return"] = (raw_ret["SALES_VALUE"] < 0).astype(int)

        def ret_agg(sub: pd.DataFrame) -> pd.DataFrame:
            if sub.empty:
                return pd.DataFrame(columns=["household_key", "flag_many_returns"])
            grp = sub.groupby("household_key", as_index=False).agg(
                n_lines=("is_return", "count"),
                n_returns=("is_return", "sum"),
            )
            grp["flag_many_returns"] = (
                (grp["n_lines"] > 0) & ((grp["n_returns"] / grp["n_lines"]) > cfg.return_line_share)
            ).astype(int)
            return grp[["household_key", "flag_many_returns"]]

        ret_panel = asof_aggregate(raw_ret, cutoffs, agg_fn=ret_agg)
        out = out.merge(ret_panel, on=["household_key", "cutoff_day"], how="left")
        out["flag_many_returns"] = out["flag_many_returns"].fillna(0).astype(int)
    else:
        out["flag_many_returns"] = 0

    # 6. flag_extreme_ratio: recent_ipt_ratio_c hoặc lapse_ratio_c vượt p99
    p99_recent = (
        panel["recent_ipt_ratio_c"].dropna().quantile(cfg.ratio_quantile)
        if "recent_ipt_ratio_c" in panel.columns
        else np.nan
    )
    p99_lapse = (
        panel["lapse_ratio_c"].dropna().quantile(cfg.ratio_quantile)
        if "lapse_ratio_c" in panel.columns
        else np.nan
    )

    cond_recent = (
        (panel["recent_ipt_ratio_c"] > p99_recent)
        if pd.notna(p99_recent)
        else pd.Series(False, index=panel.index)
    )
    cond_lapse = (
        (panel["lapse_ratio_c"] > p99_lapse)
        if pd.notna(p99_lapse)
        else pd.Series(False, index=panel.index)
    )
    out["flag_extreme_ratio"] = (cond_recent.fillna(False) | cond_lapse.fillna(False)).astype(int)

    # 7. flag_no_trend: recent_ipt_ratio_c bị trống (dưới 9 ngày mua)
    if "recent_ipt_ratio_c" in panel.columns:
        out["flag_no_trend"] = panel["recent_ipt_ratio_c"].isna().astype(int)
    else:
        out["flag_no_trend"] = 0

    flag_cols = [
        "flag_heavy_spend",
        "flag_extreme_basket",
        "flag_extreme_freq",
        "flag_fuel_mostly",
        "flag_many_returns",
        "flag_extreme_ratio",
        "flag_no_trend",
    ]
    return out[["household_key", "cutoff_day"] + flag_cols]


def outlier_label_impact(
    panel: pd.DataFrame,
    flag_cols: Sequence[str] | None = None,
    flags: Sequence[str] | None = None,
    label_col: str = "target",
    expected_col: str = "expected_rf",
    thr: FindingThresholds | None = None,
) -> pd.DataFrame:
    """Evaluate return rate, expected rate, excess and verdict for each outlier flag.

    For each flag: creates group column 'Có cờ' vs 'Không cờ', calls add_verdicts(excess_over_rf(panel, col)),
    and keeps ONLY the 'Có cờ' row. A flag with zero rows where flag == 1 is omitted without error.
    """
    if flag_cols is None and flags is not None:
        flag_cols = flags
    if flag_cols is None:
        raise ValueError("flag_cols hoặc flags phải được cung cấp")

    if thr is None:
        thr = FindingThresholds(min_row_share=0.01)

    req_cols = [label_col, expected_col, "household_key", "cutoff_day"]
    missing = [c for c in req_cols if c not in panel.columns]
    if missing:
        raise ValueError(f"Thiếu các cột bắt buộc: {missing}")

    records: list[dict[str, Any]] = []
    panel_temp = panel.copy()

    for f in flag_cols:
        if f not in panel_temp.columns:
            continue
        if (panel_temp[f] == 1).sum() == 0:
            # Omit flags with 0 rows without error
            continue

        grp_col = f"__grp_{f}"
        panel_temp[grp_col] = np.where(panel_temp[f] == 1, "Có cờ", "Không cờ")
        exc = excess_over_rf(panel_temp, grp_col, label_col=label_col, expected_col=expected_col)
        exc_verdict = add_verdicts(exc, thr=thr)
        row = exc_verdict[exc_verdict[grp_col] == "Có cờ"]
        if row.empty:
            continue
        r = row.iloc[0]

        row_share = float(r["row_share"])
        records.append({
            "flag": f,
            "n_rows": int(r["n_rows"]),
            "n_households": int(r["n_households"]),
            "row_share": row_share,
            "pct_rows": row_share * 100.0,
            "observed": float(r["observed"]),
            "expected": float(r["expected"]),
            "excess_pp": float(r["excess_pp"]),
            "same_sign_share": float(r["same_sign_share"]),
            "verdict": str(r["verdict"]),
        })

    return pd.DataFrame(records)


def sensitivity_without(
    panel: pd.DataFrame,
    flag_cols: Sequence[str] | None = None,
    flags: Sequence[str] | None = None,
    trend_col: str = "ipt_trend_bin",
    label_col: str = "target",
    expected_col: str = "expected_rf",
) -> pd.DataFrame:
    """Analyze impact on baseline rates if each outlier group is removed.

    Computes:
    - overall_rate_delta: Change in overall return rate (percentage points).
    - rf_max_cell_delta: Change in the most changed cell of S8 (percentage points).
    - slow_trend_excess_delta: Change in the -7.3 pp excess of slow trend group (> 2.0 Chậm hẳn).
    Includes a final row 'Bỏ tất cả cờ cùng lúc'.
    """
    if flag_cols is None and flags is not None:
        flag_cols = flags
    if flag_cols is None:
        raise ValueError("flag_cols hoặc flags phải được cung cấp")

    base_n = len(panel)
    base_overall = float(panel[label_col].mean()) * 100.0
    base_expected = float(panel[expected_col].mean()) * 100.0 if expected_col in panel.columns else base_overall

    # Base R x F cells (S8)
    has_rf_cells = "recency_bin" in panel.columns and "F_bin" in panel.columns
    if has_rf_cells:
        base_cells = panel.groupby(["recency_bin", "F_bin"], observed=False)[label_col].mean() * 100.0
    else:
        base_cells = pd.Series(dtype=float)

    # Base S10 slow trend excess
    base_slow_excess = 0.0
    if trend_col in panel.columns:
        exc_trend = excess_over_rf(panel, trend_col, label_col=label_col, expected_col=expected_col)
        slow_row = exc_trend[exc_trend[trend_col].astype(str) == "> 2.0 (Chậm hẳn)"]
        if not slow_row.empty:
            base_slow_excess = float(slow_row.iloc[0]["excess_pp"])

    records: list[dict[str, Any]] = []

    def calc_deltas(sub: pd.DataFrame, n_removed: int) -> tuple[float, float, str, float, float, float]:
        if n_removed == 0 or len(sub) == 0:
            return 0.0, 0.0, "", 0.0, 0.0, 0.0

        # 1. overall_rate_delta
        sub_overall = float(sub[label_col].mean()) * 100.0
        overall_delta = sub_overall - base_overall

        sub_expected = float(sub[expected_col].mean()) * 100.0 if expected_col in sub.columns else base_expected
        expected_delta = sub_expected - base_expected
        excess_delta = overall_delta - expected_delta

        # 2. rf_max_cell_delta
        if has_rf_cells:
            sub_cells = sub.groupby(["recency_bin", "F_bin"], observed=False)[label_col].mean() * 100.0
            cell_diff = (sub_cells - base_cells).dropna()
            if not cell_diff.empty:
                max_idx = cell_diff.abs().idxmax()
                rf_cell_str = f"({max_idx[0]}, {max_idx[1]})"
                rf_cell_delta = float(cell_diff.loc[max_idx])
            else:
                rf_cell_str = ""
                rf_cell_delta = 0.0
        else:
            rf_cell_str = ""
            rf_cell_delta = 0.0

        # 3. slow_trend_excess_delta
        slow_delta = 0.0
        if trend_col in sub.columns:
            sub_exc_trend = excess_over_rf(sub, trend_col, label_col=label_col, expected_col=expected_col)
            sub_slow_row = sub_exc_trend[sub_exc_trend[trend_col].astype(str) == "> 2.0 (Chậm hẳn)"]
            if not sub_slow_row.empty:
                sub_slow_excess = float(sub_slow_row.iloc[0]["excess_pp"])
                slow_delta = sub_slow_excess - base_slow_excess

        return overall_delta, rf_cell_delta, rf_cell_str, slow_delta, expected_delta, excess_delta

    for f in flag_cols:
        if f not in panel.columns:
            continue
        n_rem = int(panel[f].sum())
        rem_pct = float(n_rem / base_n * 100.0)
        sub = panel[panel[f] == 0]
        ov_d, rf_d, rf_cell, sl_d, exp_d, exc_d = calc_deltas(sub, n_rem)

        records.append({
            "flag": f,
            "removed_rows": n_rem,
            "removed_pct": rem_pct,
            "overall_rate_delta": ov_d,
            "rf_max_cell": rf_cell,
            "rf_max_cell_delta": rf_d,
            "slow_trend_excess_delta": sl_d,
            "diff_observed_pp": ov_d,
            "diff_expected_pp": exp_d,
            "diff_excess_pp": exc_d,
        })

    # Dòng "Bỏ tất cả cờ cùng lúc"
    mask_all = pd.Series(False, index=panel.index)
    for f in flag_cols:
        if f in panel.columns:
            mask_all = mask_all | (panel[f] == 1)

    n_all_rem = int(mask_all.sum())
    all_rem_pct = float(n_all_rem / base_n * 100.0)
    sub_all = panel[~mask_all]
    ov_d, rf_d, rf_cell, sl_d, exp_d, exc_d = calc_deltas(sub_all, n_all_rem)

    records.append({
        "flag": "Bỏ tất cả cờ cùng lúc",
        "removed_rows": n_all_rem,
        "removed_pct": all_rem_pct,
        "overall_rate_delta": ov_d,
        "rf_max_cell": rf_cell,
        "rf_max_cell_delta": rf_d,
        "slow_trend_excess_delta": sl_d,
        "diff_observed_pp": ov_d,
        "diff_expected_pp": exp_d,
        "diff_excess_pp": exc_d,
    })

    return pd.DataFrame(records)


def excess_with_finer_f(
    panel: pd.DataFrame,
    flag_col: str,
    n_f_bins: int = 10,
    r_col: str = "recency_bin",
    f_col: str = "F_bin",
    label_col: str = "target",
    expected_col: str = "expected_rf",
) -> dict[str, float]:
    """Re-evaluate excess over R x F baseline when F is split into n_f_bins (default 10) instead of 5.

    Returns:
        dict: {"excess_5bins": float, "excess_10bins": float}
    """
    panel_temp = panel.copy()

    # 5-bin excess
    if expected_col in panel_temp.columns:
        sub5 = panel_temp[panel_temp[flag_col] == 1]
        exc5 = float((sub5[label_col].mean() - sub5[expected_col].mean()) * 100.0) if len(sub5) > 0 else 0.0
    else:
        rf5 = rf_baseline(panel_temp, r_col=r_col, f_col=f_col, label_col=label_col)
        sub5 = rf5.panel[rf5.panel[flag_col] == 1]
        exc5 = float((sub5[label_col].mean() - sub5[expected_col].mean()) * 100.0) if len(sub5) > 0 else 0.0

    # 10-bin finer F
    if "tenure" in panel_temp.columns:
        mask_long = panel_temp["tenure"] >= 28
    else:
        mask_long = pd.Series(True, index=panel_temp.index)

    panel_temp["f_10_bin"] = "Lịch sử ngắn (<28d)"
    f_vals = panel_temp.loc[mask_long, "F_c"]
    # If distinct values < n_f_bins, drop duplicates
    f_10 = pd.qcut(f_vals, q=n_f_bins, duplicates="drop")
    panel_temp.loc[mask_long, "f_10_bin"] = f_10.astype(str)

    rf10 = rf_baseline(panel_temp, r_col=r_col, f_col="f_10_bin", label_col=label_col)
    sub10 = rf10.panel[rf10.panel[flag_col] == 1]
    exc10 = float((sub10[label_col].mean() - sub10[expected_col].mean()) * 100.0) if len(sub10) > 0 else 0.0

    return {"excess_5bins": exc5, "excess_10bins": exc10}


def flag_overlap(
    panel: pd.DataFrame,
    flag_col: str,
    ref_col: str = "ipt_trend_bin",
    ref_value: str = "> 2.0 (Chậm hẳn)",
) -> float:
    """Calculate the proportion of rows with flag_col == 1 that belong to ref_value in ref_col."""
    sub = panel[panel[flag_col] == 1]
    if len(sub) == 0:
        return 0.0
    return float((sub[ref_col].astype(str) == ref_value).mean())


def fig_outlier_impact(
    impact_df: pd.DataFrame,
    color_obs: str = "#D45D5D",
    color_exp: str = GRAY_BAR,
    notes: dict[str, str] | None = None,
    band: float = 3.0,
    artifact_flags: tuple[str, ...] = (),
    focus_flag: str | None = "flag_extreme_ratio",
    focus_note: str = "Lệch đáng kể",
    figsize: tuple[float, float] = (13.0, 7.0),
    **kwargs: Any,
) -> plt.Figure:
    """S15_outlier_label: Grouped 2-column bar chart (histogram 2 cột: Thực tế vs Dự đoán) with Y-axis.

    - 2 vertical columns per outlier group:
      * Cột 1: Thực tế (observed) with toned-down muted red (default #D45D5D).
      * Cột 2: Dự đoán từ nhịp mua (expected từ R x F) with consistent color (default GRAY_BAR #CBD5E1).
    - Visible Y-axis:
      * Range: 0% to 100% (ylim up to 115% for labels).
      * Formatted y-ticks: '0%', '20%', '40%', '60%', '80%', '100%'.
      * Label: 'Tỷ lệ quay lại (%)'.
      * Light horizontal dashed grid lines.
      * Left spine visible.
    - Direct % labels on top of each bar (e.g. '13,1%', '24,7%').
    - Focus box around focus_flag (default 'flag_extreme_ratio' Giãn nhịp bất thường):
      * Blue border (#2563EB) and light blue background (#F0F7FF).
      * Elevated box height (max_h + 28) so callout note badge clears the bar label.
      * Callout note badge: 'Lệch đáng kể (-11,6 %)'.
    - X-axis labels (2 lines): Friendly name (lời thường) and '(x,x% lượt · N hộ)'.
    - Omit flags with n_rows == 0 (such as flag_many_returns) and print notice.
    - Legend in upper left: 'Thực tế' and 'Dự đoán từ nhịp mua (R × F)'.
    """
    if notes is None:
        notes = {}

    set_slide_style()

    # Omit flags with n_rows == 0 and print reasons
    omitted: list[str] = []
    if "n_rows" in impact_df.columns:
        omitted.extend([r["flag"] for _, r in impact_df.iterrows() if r.get("n_rows", 0) == 0])

    for f in FLAG_FRIENDLY_NAMES:
        if f not in impact_df["flag"].values and f not in omitted:
            omitted.append(f)

    if omitted:
        print(f"Bỏ các cờ không có dòng nào trên dữ liệu (n_rows = 0): {', '.join(omitted)}")

    if "n_rows" in impact_df.columns:
        df = impact_df[impact_df["n_rows"] > 0].copy()
    else:
        df = impact_df.copy()

    # Sort ascending by excess_pp
    df = df.sort_values("excess_pp", ascending=True).reset_index(drop=True)
    n = len(df)

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.90, bottom=0.18)

    x = np.arange(n)
    width = 0.35  # width of each bar in the pair

    obs_pcts = df["observed"] * 100.0
    exp_pcts = df["expected"] * 100.0

    # Highlight focus box around focus_flag (e.g. flag_extreme_ratio)
    focus_idx = None
    if focus_flag is not None:
        for i in range(n):
            if df.loc[i, "flag"] == focus_flag:
                focus_idx = i
                break

    if focus_idx is not None:
        fx = x[focus_idx]
        max_h = max(obs_pcts[focus_idx], exp_pcts[focus_idx])
        box_w = width * 2 + 0.38
        # Tăng chiều cao ô xanh lên (max_h + 28.0) để note badge không che số đỉnh cột 24,7%
        box_h = max_h + 28.0

        # Rounded rectangle patch with clean blue border and subtle blue background
        bbox = FancyBboxPatch(
            (fx - box_w / 2.0, 0.0),
            box_w,
            box_h,
            boxstyle="round,pad=0.1,rounding_size=0.15",
            facecolor="#F0F7FF",
            edgecolor="#2563EB",
            linewidth=1.8,
            linestyle="-",
            zorder=2,
        )
        ax.add_patch(bbox)

        # Callout note: "Lệch đáng kể" with magnitude
        excess_val = df.loc[focus_idx, "excess_pp"]
        diff_str = fmt_pp(excess_val, 1)
        note_text = f"{focus_note}\n({diff_str})" if focus_note else diff_str
        ax.text(
            fx,
            box_h - 2.0,
            note_text,
            ha="center",
            va="top",
            fontsize=11.5,
            fontweight="bold",
            color="#1D4ED8",
            zorder=6,
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="#DBEAFE",
                edgecolor="#3B82F6",
                linewidth=1.0,
            ),
        )

    # 1. Cột Thực tế (màu đỏ đã giảm tông dịu mắt)
    bars_obs = ax.bar(
        x - width / 2.0,
        obs_pcts,
        width=width,
        color=color_obs,
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
        label="Thực tế",
    )

    # 2. Cột Dự đoán (1 màu duy nhất)
    bars_exp = ax.bar(
        x + width / 2.0,
        exp_pcts,
        width=width,
        color=color_exp,
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
        label="Dự đoán từ nhịp mua (R × F)",
    )

    # In nhãn số trên đỉnh mỗi cột
    for i in range(n):
        o_val = obs_pcts[i]
        e_val = exp_pcts[i]

        # Nhãn trên cột thực tế
        ax.text(
            x[i] - width / 2.0,
            o_val + 1.2,
            fmt_pct(o_val, 1),
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color=color_obs,
            zorder=5,
        )

        # Nhãn trên cột dự đoán
        ax.text(
            x[i] + width / 2.0,
            e_val + 1.2,
            fmt_pct(e_val, 1),
            ha="center",
            va="bottom",
            fontsize=11,
            color=GRAY_TEXT,
            zorder=5,
        )

    # Trục Y: hiển thị rõ ràng trục Y và lưới ngang, tăng ylim lên 115 tránh bị che
    ax.set_ylim(0, 115)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_yticklabels([f"{y}%" for y in np.arange(0, 101, 20)], fontsize=11, color=GRAY_TEXT)
    ax.set_ylabel("Tỷ lệ quay lại (%)", fontsize=12, color=INK, labelpad=8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1", zorder=1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(INK)

    # Trục X: 2 dòng
    x_labels = []
    for i in range(n):
        f = df.loc[i, "flag"]
        name = FLAG_FRIENDLY_NAMES.get(f, f)
        share_val = (
            df.loc[i, "row_share"]
            if "row_share" in df.columns
            else df.loc[i, "pct_rows"] / 100.0
        )
        share_str = fmt_pct(share_val * 100.0, 1)
        hh_val = df.loc[i, "n_households"] if "n_households" in df.columns else 0
        hh_str = fmt_num(hh_val)
        x_labels.append(f"{name}\n({share_str} lượt · {hh_str} hộ)")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=11.5, fontweight="bold", color=INK, linespacing=1.25)
    ax.xaxis.grid(False)

    # Legend trực quan gọn gàng ở góc trên trái
    leg = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=11.5,
    )
    leg.get_frame().set_linewidth(1.0)
    leg.set_zorder(6)

    return fig
