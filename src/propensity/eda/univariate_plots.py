from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

from propensity.viz.style import (
    ACCENT,
    BAR,
    FIGSIZE_FULL,
    MEDIAN,
    PERCENTILE,
    PRIMARY,
    REF,
    SERIES_2,
    TITLE,
    annotate_box,
    fmt_pct,
    set_style,
)


def plot_return_interval_bars(gaps: pd.Series, max_day: int = 20) -> plt.Figure:
    """Plot single-grid bar chart of return interval share (%) for days 1..max_day."""
    set_style()
    total = len(gaps)
    days = list(range(1, max_day + 1))
    counts = [int((gaps == d).sum()) for d in days]
    pcts = [c / total * 100.0 for c in counts]

    fig, ax = plt.subplots(figsize=FIGSIZE_FULL, dpi=150)
    colors = [
        PRIMARY if d == 7 else ("#2563EB" if d == 14 else BAR)
        for d in days
    ]

    x = np.arange(len(days))
    bars = ax.bar(x, pcts, color=colors, edgecolor="white", linewidth=0.9, alpha=0.9, zorder=3)

    for idx in (6, 13):
        if idx < len(bars):
            h = bars[idx].get_height()
            ax.text(
                bars[idx].get_x() + bars[idx].get_width() / 2.0,
                h + 0.35,
                f"Ngày {idx + 1}\n{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=PRIMARY,
            )

    pct_7 = float((gaps <= 7).mean() * 100.0)
    pct_14 = float((gaps <= 14).mean() * 100.0)
    annotate_box(
        ax,
        f"Tổng lượt quay lại: {total:,}\n"
        f"• Trong ≤ 7 ngày: {pct_7:.1f}%\n"
        f"• Trong ≤ 14 ngày: {pct_14:.1f}%\n"
        f"• Median: {gaps.median():.0f} ngày",
        loc="upper right",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in days], fontsize=9.0)
    ax.set_xlabel("Khoảng cách giữa 2 lần mua liên tiếp (Ngày)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Tỷ trọng lượt quay lại (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(pcts) * 1.25)
    fmt_pct(ax, axis="y")
    ax.set_title(
        "Phân phối khoảng cách giữa 2 lần mua liên tiếp (Ngày 1–20) — Nổi bật chu kỳ 7 ngày & 14 ngày",
        fontsize=11.5,
        fontweight="bold",
        color=TITLE,
        pad=12,
    )
    fig.tight_layout()
    return fig


def plot_return_interval_cumulative(gaps: pd.Series, max_day: int = 30) -> plt.Figure:
    """Plot single-grid cumulative percentage curve (ECDF) of return intervals."""
    set_style()
    total = len(gaps)
    days = np.arange(1, max_day + 1)
    cum_pct = np.array([(gaps <= d).sum() / total * 100.0 for d in days])

    fig, ax = plt.subplots(figsize=FIGSIZE_FULL, dpi=150)
    ax.plot(days, cum_pct, color=PRIMARY, linewidth=2.4, marker="o", markersize=4.2, zorder=4)
    ax.fill_between(days, 0, cum_pct, color=BAR, alpha=0.2, zorder=2)

    for target_day, color in [(7, ACCENT), (14, REF)]:
        if target_day <= max_day:
            val = float(cum_pct[target_day - 1])
            ax.axvline(target_day, color=color, linestyle="--", linewidth=1.3, alpha=0.85, zorder=3)
            ax.axhline(val, color=color, linestyle=":", linewidth=1.1, alpha=0.7, zorder=3)
            ax.scatter([target_day], [val], color=color, s=55, zorder=5)
            ax.annotate(
                f"Mốc {target_day} ngày: {val:.1f}%",
                xy=(target_day, val),
                xytext=(target_day + 2.0, val - 10.0),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.4),
                fontsize=9.0,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=color, alpha=0.95),
                zorder=6,
            )

    ax.set_xlim(1, max_day)
    ax.set_ylim(0, 105)
    fmt_pct(ax, axis="y")
    ax.set_xlabel("Số ngày kể từ lần mua trước (Ngày)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Tỷ lệ lượt quay lại tích lũy (%)", fontsize=9.5, fontweight="bold")
    ax.set_title(
        f"Tỷ lệ tích lũy lượt mua lặp lại trong {max_day} ngày đầu — 77.9% diễn ra trong tuần đầu tiên",
        fontsize=11.5,
        fontweight="bold",
        color=TITLE,
        pad=12,
    )
    fig.tight_layout()
    return fig


def plot_customer_metric_hist(
    series: pd.Series,
    *,
    title: str,
    xlabel: str,
    ylabel: str = "Số lượng quan sát",
    clip_quantile: float | None = 0.99,
    bins: int = 40,
    ref_lines: Sequence[tuple[float, str, str]] | None = None,
    unit_fmt: str = ".2f",
) -> plt.Figure:
    """Plot a clean single-grid histogram with median/P90 guides and summary callout box."""
    set_style()
    s = pd.to_numeric(series, errors="coerce").dropna()
    n_total = len(s)
    mean_v = float(s.mean())
    med_v = float(s.median())
    p25, p75, p90 = [float(v) for v in np.percentile(s, [25, 75, 90])]
    skew_v = float(s.skew())

    if clip_quantile is not None and 0.0 < clip_quantile < 1.0:
        cap = float(s.quantile(clip_quantile))
        s_plot = s[s <= cap]
        n_clipped = n_total - len(s_plot)
        clip_note = f"\n• Cắt đuôi >P{clip_quantile * 100:.1f} ({cap:{unit_fmt}}): {n_clipped:,}"
    else:
        s_plot = s
        clip_note = ""

    fig, ax = plt.subplots(figsize=FIGSIZE_FULL, dpi=150)
    ax.hist(s_plot, bins=bins, color=BAR, edgecolor="white", linewidth=0.8, alpha=0.88, zorder=3)

    ax.axvline(med_v, color=MEDIAN, linestyle="--", linewidth=1.8, label=f"Median: {med_v:{unit_fmt}}", zorder=4)
    ax.axvline(p90, color=PERCENTILE, linestyle=":", linewidth=1.5, label=f"P90: {p90:{unit_fmt}}", zorder=4)

    if ref_lines:
        for val, lbl, col in ref_lines:
            ax.axvline(val, color=col, linestyle="-.", linewidth=1.6, label=lbl, zorder=4)

    annotate_box(
        ax,
        f"N = {n_total:,}\n"
        f"• Mean: {mean_v:{unit_fmt}} | Median: {med_v:{unit_fmt}}\n"
        f"• IQR: [{p25:{unit_fmt}}, {p75:{unit_fmt}}]\n"
        f"• Skewness: {skew_v:.2f}"
        f"{clip_note}",
        loc="upper right",
    )

    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel(xlabel, fontsize=9.5, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=TITLE, pad=12)
    ax.legend(loc="upper center", frameon=True)
    fig.tight_layout()
    return fig


def plot_revenue_lorenz(
    total_spend: pd.Series,
    *,
    descending: bool = False,
    sort_descending: bool | None = None,
    ascending: bool | None = None,
) -> plt.Figure:
    """Plot single-grid concentration curve for household total revenue.

    Parameters
    ----------
    total_spend : pd.Series
        Household total spend values.
    descending : bool, default False
        If True, sort households from highest spend to lowest (Pareto / concentration curve).
        If False (default), sort from lowest spend to highest (standard Lorenz curve).
    sort_descending : bool, optional
        Alias for descending.
    ascending : bool, optional
        Inverse alias for descending (ascending=False sets descending=True).

    Returns
    -------
    plt.Figure
    """
    if sort_descending is not None:
        descending = sort_descending
    if ascending is not None:
        descending = not ascending

    set_style()
    vals_asc = np.sort(pd.to_numeric(total_spend, errors="coerce").dropna().to_numpy())
    n = len(vals_asc)

    # Standard Gini coefficient (always computed on ascending values)
    cum_rev_asc = np.concatenate([[0.0], np.cumsum(vals_asc) / vals_asc.sum() * 100.0])
    cum_hh_asc = np.concatenate([[0.0], np.arange(1, n + 1) / n * 100.0])
    area_under = float(np.trapezoid(cum_rev_asc / 100.0, cum_hh_asc / 100.0))
    gini = 1.0 - 2.0 * area_under

    fig, ax = plt.subplots(figsize=FIGSIZE_FULL, dpi=150)
    ax.plot(
        [0, 100],
        [0, 100],
        color=PERCENTILE,
        linestyle="--",
        linewidth=1.3,
        label="Đường bình đẳng tuyệt đối (Equality line)",
        zorder=2,
    )

    if descending:
        vals = vals_asc[::-1]
        cum_hh = np.concatenate([[0.0], np.arange(1, n + 1) / n * 100.0])
        cum_rev = np.concatenate([[0.0], np.cumsum(vals) / vals.sum() * 100.0])

        idx_20 = int(round(0.2 * n))
        top_20_rev = float(cum_rev[idx_20])

        ax.plot(
            cum_hh,
            cum_rev,
            color=PRIMARY,
            linewidth=2.4,
            label=f"Đường cong tích lũy Pareto (Gini = {gini:.3f})",
            zorder=4,
        )
        ax.fill_between(cum_hh, cum_rev, cum_hh, color=BAR, alpha=0.22, zorder=1)

        ax.scatter([20.0], [top_20_rev], color=ACCENT, s=65, zorder=5)
        ax.vlines(20.0, 0, top_20_rev, color=ACCENT, linestyle=":", linewidth=1.3, zorder=3)
        ax.hlines(top_20_rev, 0, 20.0, color=ACCENT, linestyle=":", linewidth=1.3, zorder=3)

        ax.annotate(
            f"Top 20% hộ chi tiêu cao nhất\nđóng góp {top_20_rev:.1f}% tổng doanh thu",
            xy=(20.0, top_20_rev),
            xytext=(35.0, top_20_rev - 14.0),
            arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.5),
            fontsize=9.5,
            fontweight="bold",
            color=ACCENT,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor=ACCENT, alpha=0.95),
            zorder=6,
        )

        ax.set_xlabel("Tỷ lệ tích lũy hộ gia đình (xếp từ chi tiêu cao đến thấp, %)", fontsize=9.5, fontweight="bold")
        ax.set_title(
            f"Mức độ tập trung doanh thu theo hộ gia đình (Cao → Thấp) — Top 20% đóng góp {top_20_rev:.1f}% (Gini = {gini:.3f})",
            fontsize=11.5,
            fontweight="bold",
            color=TITLE,
            pad=12,
        )
        ax.legend(loc="lower right")
    else:
        cum_hh = cum_hh_asc
        cum_rev = cum_rev_asc

        idx_80 = int(round(0.8 * n))
        bottom_80_rev = float(cum_rev[idx_80])
        top_20_rev = 100.0 - bottom_80_rev

        ax.plot(
            cum_hh,
            cum_rev,
            color=PRIMARY,
            linewidth=2.4,
            label=f"Đường cong Lorenz doanh thu (Gini = {gini:.3f})",
            zorder=4,
        )
        ax.fill_between(cum_hh, cum_rev, cum_hh, color=BAR, alpha=0.22, zorder=1)

        ax.scatter([80.0], [bottom_80_rev], color=ACCENT, s=65, zorder=5)
        ax.vlines(80.0, 0, bottom_80_rev, color=ACCENT, linestyle=":", linewidth=1.3, zorder=3)
        ax.hlines(bottom_80_rev, 0, 80.0, color=ACCENT, linestyle=":", linewidth=1.3, zorder=3)

        ax.annotate(
            f"Top 20% hộ chi tiêu cao nhất\nđóng góp {top_20_rev:.1f}% tổng doanh thu",
            xy=(80.0, bottom_80_rev),
            xytext=(38.0, bottom_80_rev + 14.0),
            arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.5),
            fontsize=9.5,
            fontweight="bold",
            color=ACCENT,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor=ACCENT, alpha=0.95),
            zorder=6,
        )

        ax.set_xlabel("Tỷ lệ tích lũy hộ gia đình (xếp từ chi tiêu thấp đến cao, %)", fontsize=9.5, fontweight="bold")
        ax.set_title(
            f"Mức độ tập trung doanh thu theo hộ gia đình — Top 20% đóng góp {top_20_rev:.1f}% (Gini = {gini:.3f})",
            fontsize=11.5,
            fontweight="bold",
            color=TITLE,
            pad=12,
        )
        ax.legend(loc="upper left")

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    fmt_pct(ax, axis="x")
    fmt_pct(ax, axis="y")
    ax.set_ylabel("Tỷ lệ tích lũy tổng doanh thu (%)", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_quantity_bands(quantity: pd.Series) -> plt.Figure:
    """Plot single-grid bar chart of QUANTITY grouped into meaningful discrete bands."""
    set_style()
    q = pd.to_numeric(quantity, errors="coerce").dropna()
    q_pos = q[q > 0]
    total = len(q_pos)

    bins = [0, 1, 2, 5, 10, 50, float("inf")]
    labels = ["1", "2", "3–5", "6–10", "11–50", "> 50"]
    banded = pd.cut(q_pos, bins=bins, labels=labels, right=True)
    counts = banded.value_counts().reindex(labels, fill_value=0)
    pcts = counts / total * 100.0

    fig, ax = plt.subplots(figsize=FIGSIZE_FULL, dpi=150)
    colors = [PRIMARY if lbl == "1" else (ACCENT if lbl == "> 50" else BAR) for lbl in labels]
    x = np.arange(len(labels))
    bars = ax.bar(x, pcts.values, color=colors, edgecolor="white", linewidth=1.0, alpha=0.9, zorder=3)

    for bar, cnt, pct in zip(bars, counts.values, pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.2,
            f"{pct:.2f}%\n({cnt:,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=TITLE,
        )

    annotate_box(
        ax,
        f"Tổng dòng QUANTITY > 0: {total:,}\n"
        f"• Max QUANTITY: {q_pos.max():,.0f}\n"
        f"• Median: {q_pos.median():.0f} | P99: {q_pos.quantile(0.99):.0f}",
        loc="upper right",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="semibold")
    ax.set_xlabel("Nhóm số lượng mỗi dòng giao dịch (QUANTITY)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Tỷ trọng dòng giao dịch (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(pcts.values) * 1.22)
    fmt_pct(ax, axis="y")
    ax.set_title(
        "Phân phối biến QUANTITY theo nhóm — Đa số là 1–2 đơn vị nhưng tồn tại đuôi cực đại (> 50)",
        fontsize=11.5,
        fontweight="bold",
        color=TITLE,
        pad=12,
    )
    fig.tight_layout()
    return fig


def plot_top_quantity_commodities(
    df_tx: pd.DataFrame,
    df_prod: pd.DataFrame,
    *,
    top_quantile: float = 0.9999,
    top_n: int = 10,
) -> plt.Figure:
    """Plot single-grid horizontal bar chart of top commodities in extreme QUANTITY tail."""
    set_style()
    threshold = float(df_tx["QUANTITY"].quantile(top_quantile))
    extreme = df_tx[df_tx["QUANTITY"] >= threshold][["PRODUCT_ID", "QUANTITY"]].merge(
        df_prod[["PRODUCT_ID", "COMMODITY_DESC", "DEPARTMENT"]],
        on="PRODUCT_ID",
        how="left",
    )
    extreme["COMMODITY_DESC"] = extreme["COMMODITY_DESC"].fillna("UNKNOWN").astype(str).str.strip()
    top_counts = extreme["COMMODITY_DESC"].value_counts().head(top_n).iloc[::-1]
    total_extreme = len(extreme)

    fig, ax = plt.subplots(figsize=FIGSIZE_FULL, dpi=150)
    colors = [ACCENT if "GASOLINE" in name.upper() else BAR for name in top_counts.index]
    y = np.arange(len(top_counts))
    bars = ax.barh(y, top_counts.values, color=colors, edgecolor="white", height=0.68, alpha=0.92, zorder=3)

    for bar, cnt in zip(bars, top_counts.values):
        pct = cnt / total_extreme * 100.0
        ax.text(
            bar.get_width() + max(top_counts.values) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=TITLE,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(top_counts.index, fontsize=9.0, fontweight="semibold")
    ax.set_xlim(0, max(top_counts.values) * 1.25)
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel(f"Số dòng trong Top {(1 - top_quantile) * 100:.2f}% QUANTITY (≥ {threshold:,.0f})", fontsize=9.5, fontweight="bold")
    ax.set_title(
        f"Top {top_n} nhóm hàng xuất hiện trong nhóm ngoại lai QUANTITY cực đại (≥ {threshold:,.0f})",
        fontsize=11.5,
        fontweight="bold",
        color=TITLE,
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_baskets_by_day_of_week(df_tx: pd.DataFrame) -> plt.Figure:
    """Plot single-grid bar chart of unique baskets across the 7-day weekly cycle."""
    set_style()
    baskets = df_tx[["BASKET_ID", "DAY"]].drop_duplicates().copy()
    baskets["dow"] = ((baskets["DAY"] - 1) % 7) + 1
    counts = baskets.groupby("dow")["BASKET_ID"].nunique().reindex(range(1, 8), fill_value=0)
    pcts = counts / counts.sum() * 100.0

    peak_days = set(counts.nlargest(2).index)
    colors = [PRIMARY if d in peak_days else BAR for d in counts.index]

    fig, ax = plt.subplots(figsize=FIGSIZE_FULL, dpi=150)
    x = np.arange(len(counts))
    bars = ax.bar(x, counts.values, color=colors, edgecolor="white", linewidth=1.0, alpha=0.9, zorder=3)

    for bar, cnt, pct in zip(bars, counts.values, pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + counts.max() * 0.015,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=TITLE,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"Ngày {d}" for d in counts.index], fontsize=9.5, fontweight="semibold")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Ngày thứ trong chu kỳ tuần ((DAY - 1) % 7 + 1)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Số lượng giỏ hàng (Baskets)", fontsize=9.5, fontweight="bold")
    ax.set_title(
        "Số lượng giỏ hàng theo 7 ngày trong chu kỳ tuần — Đỉnh mua sắm tập trung ở 2 ngày cuối chu kỳ",
        fontsize=11.5,
        fontweight="bold",
        color=TITLE,
        pad=12,
    )
    fig.tight_layout()
    return fig


def plot_baskets_by_hour(df_tx: pd.DataFrame) -> plt.Figure:
    """Plot single-grid bar chart of unique baskets by hour of day (0..23)."""
    set_style()
    baskets = df_tx[["BASKET_ID", "TRANS_TIME"]].drop_duplicates().copy()
    baskets["hour"] = (pd.to_numeric(baskets["TRANS_TIME"], errors="coerce").fillna(0).astype(int) // 100).clip(0, 23)
    counts = baskets.groupby("hour")["BASKET_ID"].nunique().reindex(range(24), fill_value=0)

    peak_hours = set(counts.nlargest(4).index)
    colors = [PRIMARY if h in peak_hours else BAR for h in counts.index]

    fig, ax = plt.subplots(figsize=FIGSIZE_FULL, dpi=150)
    x = np.arange(24)
    ax.bar(x, counts.values, color=colors, edgecolor="white", linewidth=0.8, alpha=0.9, zorder=3)

    peak_h = int(counts.idxmax())
    peak_v = int(counts.max())
    peak_4_share = float(counts.loc[list(peak_hours)].sum() / counts.sum() * 100.0)
    annotate_box(
        ax,
        f"Tổng giỏ hàng: {counts.sum():,}\n"
        f"• Giờ cao điểm nhất: {peak_h:02d}:00 ({peak_v:,} giỏ)\n"
        f"• Top 4 giờ cao điểm chiếm: {peak_4_share:.1f}%",
        loc="upper left",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{h:02d}h" for h in range(24)], fontsize=8.5)
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Khung giờ giao dịch trong ngày (TRANS_TIME)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Số lượng giỏ hàng (Baskets)", fontsize=9.5, fontweight="bold")
    ax.set_title(
        "Phân phối lượt mua sắm theo 24 khung giờ trong ngày — Cao điểm buổi chiều 15h–18h",
        fontsize=11.5,
        fontweight="bold",
        color=TITLE,
        pad=12,
    )
    fig.tight_layout()
    return fig


def plot_campaign_duration(campaign_desc: pd.DataFrame) -> plt.Figure:
    """Plot single-grid horizontal bar chart of duration (days) for all campaigns."""
    set_style()
    df = campaign_desc.copy()
    df["duration_days"] = df["END_DAY"] - df["START_DAY"] + 1
    df = df.sort_values(["duration_days", "CAMPAIGN"], ascending=[True, True]).reset_index(drop=True)

    type_colors = {"TypeA": PRIMARY, "TypeB": SERIES_2, "TypeC": "#10B981"}
    colors = [type_colors.get(str(t), BAR) for t in df["DESCRIPTION"]]

    fig, ax = plt.subplots(figsize=(10, 7.2), dpi=150)
    y = np.arange(len(df))
    bars = ax.barh(y, df["duration_days"], color=colors, edgecolor="white", height=0.72, alpha=0.9, zorder=3)

    for bar, dur in zip(bars, df["duration_days"]):
        ax.text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(dur)} ngày",
            va="center",
            ha="left",
            fontsize=8.0,
            color=TITLE,
        )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=col, label=lbl)
        for lbl, col in type_colors.items()
    ]
    ax.legend(handles=handles, title="Loại chiến dịch", loc="lower right", frameon=True)

    ax.set_yticks(y)
    ax.set_yticklabels([f"Campaign {int(c)}" for c in df["CAMPAIGN"]], fontsize=8.5)
    ax.set_xlim(0, df["duration_days"].max() * 1.18)
    ax.set_xlabel("Thời lượng chiến dịch (Số ngày = END_DAY - START_DAY + 1)", fontsize=9.5, fontweight="bold")
    ax.set_title(
        f"Thời lượng triển khai của {len(df)} chiến dịch tiếp thị theo phân loại (TypeA / TypeB / TypeC)",
        fontsize=11.5,
        fontweight="bold",
        color=TITLE,
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_department_spend_share(dept_summary: pd.DataFrame, top_n: int = 12) -> plt.Figure:
    """Plot single-grid horizontal bar chart of top department spend share (%) with cumulative %."""
    set_style()
    df = dept_summary.sort_values("spend_share", ascending=False).head(top_n).copy()
    df = df.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=FIGSIZE_FULL, dpi=150)
    y = np.arange(len(df))
    pcts = df["spend_share"] * 100.0
    cum_pcts = df["cum_spend_share"] * 100.0
    colors = [PRIMARY if i >= len(df) - 4 else BAR for i in range(len(df))]

    bars = ax.barh(y, pcts, color=colors, edgecolor="white", height=0.68, alpha=0.92, zorder=3)

    for bar, pct, cpct in zip(bars, pcts, cum_pcts):
        ax.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.1f}% (Tích lũy: {cpct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=TITLE,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["department"], fontsize=9.0, fontweight="semibold")
    ax.set_xlim(0, max(pcts.max() * 1.32, 70.0))
    fmt_pct(ax, axis="x")
    ax.set_xlabel("Tỷ trọng doanh số hàng hóa (%)", fontsize=9.5, fontweight="bold")
    ax.set_title(
        f"Top {top_n} ngành hàng đóng góp doanh số cao nhất — Top 4 ngành chiếm ~85% doanh thu",
        fontsize=11.5,
        fontweight="bold",
        color=TITLE,
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_demographic_distribution(
    hh_demo: pd.DataFrame,
    col: str,
    *,
    title: str,
    xlabel: str,
    order: Sequence[str] | None = None,
    horizontal: bool = False,
    total_households: int = 2500,
) -> plt.Figure:
    """Plot single-grid bar chart for a demographic attribute among profiled households."""
    set_style()
    s = hh_demo[col].fillna("Unknown").astype(str).str.strip()
    counts = s.value_counts()
    if order is not None:
        ordered_keys = [k for k in order if k in counts.index]
        remaining = [k for k in counts.index if k not in ordered_keys]
        counts = counts.reindex(ordered_keys + remaining)
    elif horizontal:
        counts = counts.iloc[::-1]

    n_demo = len(hh_demo)
    coverage_pct = n_demo / total_households * 100.0
    pcts = counts / n_demo * 100.0

    fig, ax = plt.subplots(figsize=FIGSIZE_FULL, dpi=150)
    top_label = counts.idxmax()
    colors = [PRIMARY if k == top_label else BAR for k in counts.index]

    if horizontal:
        y = np.arange(len(counts))
        bars = ax.barh(y, pcts.values, color=colors, edgecolor="white", height=0.68, alpha=0.9, zorder=3)
        for bar, cnt, pct in zip(bars, counts.values, pcts.values):
            ax.text(
                bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2.0,
                f"{pct:.1f}% ({cnt} hộ)",
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold",
                color=TITLE,
            )
        ax.set_yticks(y)
        ax.set_yticklabels(counts.index, fontsize=9.0, fontweight="semibold")
        ax.set_xlim(0, max(pcts.values) * 1.28)
        fmt_pct(ax, axis="x")
        ax.set_xlabel(f"Tỷ trọng trong nhóm có nhân khẩu học (%, n = {n_demo:,})", fontsize=9.5, fontweight="bold")
        ax.set_ylabel(xlabel, fontsize=9.5, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        ax.grid(axis="y", visible=False)
    else:
        x = np.arange(len(counts))
        bars = ax.bar(x, pcts.values, color=colors, edgecolor="white", linewidth=1.0, alpha=0.9, zorder=3)
        for bar, cnt, pct in zip(bars, counts.values, pcts.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.8,
                f"{pct:.1f}%\n({cnt} hộ)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=TITLE,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(counts.index, fontsize=9.5, fontweight="semibold")
        ax.set_ylim(0, max(pcts.values) * 1.22)
        fmt_pct(ax, axis="y")
        ax.set_xlabel(xlabel, fontsize=9.5, fontweight="bold")
        ax.set_ylabel(f"Tỷ trọng (%, n = {n_demo:,})", fontsize=9.5, fontweight="bold")

    annotate_box(
        ax,
        f"Độ phủ nhân khẩu học: {n_demo:,} / {total_households:,} hộ ({coverage_pct:.1f}%)\n"
        f"Lưu ý: {total_households - n_demo:,} hộ ({100 - coverage_pct:.1f}%) thiếu hồ sơ nhân khẩu học",
        loc="upper right" if not horizontal else "lower right",
    )
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=TITLE, pad=12)
    fig.tight_layout()
    return fig
