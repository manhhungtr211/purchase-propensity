"""Biểu đồ so sánh tỷ lệ nhãn theo nhóm hộ (một biểu đồ cho mỗi hình)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from propensity.eda.style import ACCENT, BAR, PRIMARY, REF, set_style

_SPLIT_MARKERS = {"val": ("D", "Val"), "test": ("s", "Test")}


def _by_group(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy indexed by the group label as string."""
    out = df.copy()
    out.index = out["group"].astype(str)
    return out


def plot_segment_label_rates(
    rate_tbl: pd.DataFrame,
    title: str,
    xlabel: str,
    overall_rate: float | None = None,
    min_n: int = 200,
) -> plt.Figure:
    """Cột = tỷ lệ mua của Train (kèm khoảng tin cậy 95%); chấm = Val / Test cùng ngưỡng nhóm."""
    set_style()
    groups = list(dict.fromkeys(rate_tbl["group"].astype(str)))
    x = np.arange(len(groups))
    train = _by_group(rate_tbl[rate_tbl["split"].astype(str) == "train"])

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=140)
    heights = [float(train.loc[g, "rate"]) * 100 if g in train.index else np.nan for g in groups]
    lows = [float(train.loc[g, "ci_low"]) * 100 if g in train.index else np.nan for g in groups]
    highs = [float(train.loc[g, "ci_high"]) * 100 if g in train.index else np.nan for g in groups]
    ns = [int(train.loc[g, "n"]) if g in train.index else 0 for g in groups]

    ax.bar(x, np.nan_to_num(heights), width=0.62, color=BAR, edgecolor="white", label="Train (cột, khoảng tin cậy 95%)")
    ax.errorbar(
        x,
        np.nan_to_num(heights),
        yerr=[np.nan_to_num(np.array(heights) - np.array(lows)), np.nan_to_num(np.array(highs) - np.array(heights))],
        fmt="none",
        ecolor="#334155",
        capsize=3,
        lw=1.2,
    )
    label_top = {i: max(hi, h) for i, (h, hi) in enumerate(zip(heights, highs)) if not np.isnan(h)}

    for split, (marker, name) in _SPLIT_MARKERS.items():
        sub = rate_tbl[(rate_tbl["split"].astype(str) == split) & (rate_tbl["n"] >= min_n)]
        if sub.empty:
            continue
        sub = _by_group(sub)
        xs = [i for i, g in enumerate(groups) if g in sub.index]
        ys = [float(sub.loc[g, "rate"]) * 100 for g in groups if g in sub.index]
        ax.scatter(xs, ys, marker=marker, s=46, color=ACCENT if split == "test" else PRIMARY,
                   edgecolors="white", linewidths=1.0, zorder=5, label=name)
        for xi_, y_ in zip(xs, ys):
            label_top[xi_] = max(label_top.get(xi_, 0.0), y_)

    # Nhãn % đặt phía trên cột, khoảng tin cậy và các chấm Val/Test để không bị che
    for xi, h in enumerate(heights):
        if not np.isnan(h):
            ax.text(xi, label_top[xi] + 2.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=10,
                    fontweight="bold", color=PRIMARY)

    if overall_rate is not None:
        ax.axhline(overall_rate * 100, color=REF, ls="--", lw=1.3, label=f"Trung bình Train ({overall_rate * 100:.1f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n(n={n:,})" for g, n in zip(groups, ns)], fontsize=9.4)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Tỷ lệ mua trong 7 ngày tới (%)")
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontweight="bold", pad=24)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EEF2F6", lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def plot_rate_within_strata(
    tbl: pd.DataFrame,
    title: str,
    xlabel: str,
    strata_title: str,
) -> plt.Figure:
    """Mỗi đường là một tầng (ví dụ nhóm tần suất); trục x là nhóm đang xét."""
    set_style()
    groups = list(dict.fromkeys(tbl["group"].astype(str)))
    strata = list(dict.fromkeys(tbl["stratum"].astype(str)))
    palette = [PRIMARY, "#0D9488", REF, ACCENT, "#7C3AED", "#475569"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=140)
    for j, s in enumerate(strata):
        sub = _by_group(tbl[tbl["stratum"].astype(str) == s])
        ys = [float(sub.loc[g, "rate"]) * 100 if g in sub.index and not np.isnan(sub.loc[g, "rate"]) else np.nan for g in groups]
        ax.plot(range(len(groups)), ys, marker="o", lw=2.2, color=palette[j % len(palette)], label=s)

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=9.4)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Tỷ lệ mua trong 7 ngày tới (%)")
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontweight="bold", pad=24)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EEF2F6", lw=0.8)
    ax.legend(title=strata_title, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6, frameon=False, fontsize=8.8)
    fig.tight_layout()
    return fig


def plot_basket_concentration(
    tbl: pd.DataFrame,
    summary: dict[str, float],
    title: str,
    xlabel: str = "Nhóm hộ theo số giỏ (1 = ít giỏ nhất → cuối = nhiều giỏ nhất, mỗi nhóm bằng số hộ)",
) -> plt.Figure:
    """Cột = % tổng số giỏ của từng nhóm hộ; đường = % giỏ tích lũy; đường chấm = nếu chia đều."""
    set_style()
    groups = tbl["group"].astype(int).to_numpy()
    share = tbl["share_of_baskets"].to_numpy() * 100
    cum = tbl["cum_share_of_baskets"].to_numpy() * 100
    n = len(groups)

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=140)
    colors = [PRIMARY if g == groups[-1] else BAR for g in groups]
    ax.bar(groups, share, width=0.66, color=colors, edgecolor="white", label="% tổng số giỏ của nhóm")
    for g, s, (_, row) in zip(groups, share, tbl.iterrows()):
        ax.text(g, s + 1.6, f"{s:.1f}%", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=PRIMARY,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2}, zorder=6)
        ax.text(g, -7.5, f"trung vị\n{row['median_baskets']:.0f} giỏ", ha="center", va="top", fontsize=8.2, color="#475569")
    ax.plot(groups, cum, marker="o", lw=2.2, color=ACCENT, label="% giỏ tích lũy")
    ax.plot(groups, np.arange(1, n + 1) / n * 100, ls=":", lw=1.4, color=REF, label="Nếu chia đều giữa các hộ")

    ax.set_xticks(groups)
    ax.set_xticklabels([str(g) for g in groups], fontsize=9.6)
    ax.set_ylim(0, 108)
    ax.set_ylabel("% tổng số giỏ hàng")
    ax.set_xlabel(xlabel, labelpad=34)
    ax.set_title(
        f"{title}\nNhóm nhiều giỏ nhất chiếm {summary['top_group_share'] * 100:.1f}% · 20% hộ đầu chiếm "
        f"{summary['share_of_top20pct'] * 100:.1f}% · Gini = {summary['gini']:.2f}",
        fontweight="bold",
        pad=24,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EEF2F6", lw=0.8)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    return fig
