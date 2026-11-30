"""Charts for ``shap_analysis`` results (one chart per figure, Part 1 palette)."""

from __future__ import annotations

from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from propensity.modeling.shap_analysis import ShapResult

_COLOR_PRIMARY: Final = "#1E40AF"
_COLOR_ACCENT: Final = "#DC2626"
_COLOR_TEXT: Final = "#1F2937"
_COLOR_MUTED: Final = "#64748B"
_COLOR_BAR: Final = "#93C5FD"
_COLOR_NAN: Final = "#777777"
_VALUE_CMAP: Final = LinearSegmentedColormap.from_list(
    "shap_blue_red", ["#008bfb", "#5e35b1", "#c2185b", "#ff0051"]
)


def _beeswarm_offsets(values: np.ndarray, row_height: float = 0.38, nbins: int = 100) -> np.ndarray:
    """Density-stacked vertical offsets matching classic SHAP beeswarm plots."""
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype="float64")
    lo, hi = float(np.min(values)), float(np.max(values))
    if hi <= lo:
        order = np.arange(n, dtype="float64")
        return ((order % 2) * 2 - 1) * (order // 2) / max(n / 2, 1.0) * row_height

    edges = np.linspace(lo, hi, nbins + 1)
    bins = np.clip(np.digitize(values, edges) - 1, 0, nbins - 1)
    quant = np.round(values, 6)
    offsets = np.zeros(n, dtype="float64")
    max_half = 0.0
    for b in np.unique(bins):
        pos = np.flatnonzero(bins == b)
        count = len(pos)
        if count <= 1:
            continue
        # sort inside bin for smooth colour/position layering
        pos = pos[np.argsort(quant[pos], kind="mergesort")]
        ranks = np.arange(count, dtype="float64")
        # 0, +1, -1, +2, -2, ...
        signed = np.where(ranks % 2 == 1, (ranks + 1) / 2.0, -ranks / 2.0)
        offsets[pos] = signed
        max_half = max(max_half, float(np.max(np.abs(signed))))
    if max_half > 0:
        offsets = offsets / max_half * row_height
    return offsets


def _style(ax, title: str, xlabel: str) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", color=_COLOR_TEXT, loc="left")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def plot_importance_bar(importance: pd.DataFrame, title: str, top: int = 20) -> Figure:
    """Horizontal bars of mean |SHAP| for the top features; label = share of the total."""
    data = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.38 * len(data) + 1.6), dpi=150)
    colors = [_COLOR_PRIMARY] * len(data)
    if "direction" in data:
        colors = [
            _COLOR_ACCENT if d > 0 else _COLOR_PRIMARY if d < 0 else _COLOR_MUTED
            for d in data["direction"].fillna(0.0)
        ]
    ax.barh(data["feature"], data["mean_abs_shap"], color=colors, alpha=0.85)
    for y, (v, s) in enumerate(zip(data["mean_abs_shap"], data["share"])):
        ax.text(v, y, f" {s:.1%}", va="center", fontsize=8.5, color=_COLOR_TEXT)
    _style(ax, title, "mean |SHAP| (log-odds)")
    if "direction" in data:
        ax.text(
            0.99, 0.02, "đỏ: giá trị cao đẩy xác suất lên · xanh: giá trị cao kéo xuống · xám: categorical",
            transform=ax.transAxes, ha="right", fontsize=8, color=_COLOR_MUTED,
        )
    fig.tight_layout()
    return fig


def plot_group_bar(groups: pd.DataFrame, title: str) -> Figure:
    """Net contribution of each feature group (mean |row-wise signed sum|)."""
    data = groups.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(data) + 1.6), dpi=150)
    ax.barh(data["group"], data["mean_abs_net_shap"], color=_COLOR_BAR, edgecolor=_COLOR_PRIMARY)
    for y, (v, s, n) in enumerate(zip(data["mean_abs_net_shap"], data["share"], data["n_features"])):
        ax.text(v, y, f" {s:.1%} ({n} feature)", va="center", fontsize=8.5, color=_COLOR_TEXT)
    _style(ax, title, "mean |tổng SHAP của nhóm| (log-odds)")
    fig.tight_layout()
    return fig


def plot_beeswarm(
    result: ShapResult,
    x: pd.DataFrame,
    top: int = 20,
    max_points: int = 4000,
    seed: int = 42,
    title: str | None = None,
) -> Figure:
    """Classic SHAP Beeswarm plot: one row per top feature, density-stacked dots, blue→pink value colour."""
    values = result.values
    order = values.abs().mean().sort_values(ascending=False).index[:top][::-1]
    rng = np.random.default_rng(seed)
    idx = values.index if len(values) <= max_points else rng.choice(values.index, max_points, replace=False)

    fig, ax = plt.subplots(figsize=(11, 0.36 * len(order) + 1.5), dpi=150)
    for y, col in enumerate(order):
        ax.axhline(y, color="#E5E7EB", linewidth=0.6, zorder=0)
        shap_col = values.loc[idx, col].to_numpy(dtype="float64")
        offsets = _beeswarm_offsets(shap_col, row_height=0.38, nbins=100)
        feat = x.loc[idx, col]

        if isinstance(feat.dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(feat):
            ax.scatter(
                shap_col, y + offsets, color=_COLOR_NAN, s=8, alpha=0.75, linewidths=0, zorder=2
            )
            continue

        num = feat.astype("float64").to_numpy()
        valid = np.isfinite(num)
        if not np.all(valid):
            ax.scatter(
                shap_col[~valid],
                y + offsets[~valid],
                color=_COLOR_NAN,
                s=8,
                alpha=0.75,
                linewidths=0,
                zorder=2,
            )
        if np.any(valid):
            v = num[valid]
            lo, hi = np.nanpercentile(v, [5, 95])
            if hi <= lo:
                lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
            normed = np.clip((v - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.full_like(v, 0.5)
            # draw extreme values on top so high/low patterns stand out clearly
            draw_order = np.argsort(np.abs(normed - 0.5))
            ax.scatter(
                shap_col[valid][draw_order],
                (y + offsets[valid])[draw_order],
                c=normed[draw_order],
                cmap=_VALUE_CMAP,
                vmin=0.0,
                vmax=1.0,
                s=8,
                alpha=0.85,
                linewidths=0,
                zorder=3,
            )

    ax.axvline(0, color="#9CA3AF", linewidth=0.9, zorder=1)
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(axis="y", length=0, labelsize=9.5, colors=_COLOR_TEXT)
    ax.tick_params(axis="x", labelsize=9, colors=_COLOR_TEXT)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.6, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.set_xlabel(
        "Tác động lên dự đoán (SHAP, log-odds): bên phải = khả năng quay lại cao hơn",
        fontsize=9.5,
        color=_COLOR_TEXT,
        labelpad=6,
    )
    if title:
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=_COLOR_TEXT, loc="left", pad=10)

    sm = plt.cm.ScalarMappable(cmap=_VALUE_CMAP, norm=plt.Normalize(0, 1))
    sm.set_array([])
    bar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.015, aspect=38)
    bar.outline.set_visible(False)
    bar.set_ticks([0, 1], labels=["Thấp", "Cao"])
    bar.ax.tick_params(length=0, labelsize=9, colors=_COLOR_TEXT)
    bar.set_label("Giá trị đặc trưng", fontsize=9.5, color=_COLOR_TEXT, labelpad=6)
    fig.tight_layout()
    return fig


def plot_dependence(result: ShapResult, x: pd.DataFrame, feature: str, bins: int = 20) -> Figure:
    """SHAP of ``feature`` against its value, with the median SHAP per value bin."""
    shap = result.values[feature]
    feat = x.loc[shap.index, feature]
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    if isinstance(feat.dtype, pd.CategoricalDtype):
        stats = shap.groupby(feat.astype("object").fillna("(trống)"), observed=True).agg(["mean", "size"])
        ax.bar(stats.index.astype(str), stats["mean"], color=_COLOR_BAR, edgecolor=_COLOR_PRIMARY)
        ax.set_ylabel("SHAP trung bình (log-odds)")
        ax.tick_params(axis="x", rotation=30)
        _style(ax, f"Đóng góp theo nhóm: {feature}", feature)
    else:
        values = feat.astype("float64")
        mask = values.notna()
        lo, hi = values[mask].quantile([0.01, 0.99])
        shown = mask & values.between(lo, hi)
        ax.scatter(values[shown], shap[shown], s=4, alpha=0.25, color=_COLOR_PRIMARY, linewidths=0)
        if values[shown].nunique() > bins:
            cut = pd.qcut(values[shown], bins, duplicates="drop")
            line = shap[shown].groupby(cut, observed=True).median()
            centers = values[shown].groupby(cut, observed=True).median()
            ax.plot(centers, line, color=_COLOR_ACCENT, linewidth=2, label="median SHAP theo bin")
            ax.legend(fontsize=8.5, frameon=False)
        ax.axhline(0, color=_COLOR_MUTED, linewidth=1)
        ax.set_ylabel("SHAP (log-odds)")
        n_missing = int((~mask).sum())
        note = f"hiển thị p1–p99; thiếu giá trị: {n_missing}" if n_missing else "hiển thị p1–p99"
        ax.text(0.99, 0.02, note, transform=ax.transAxes, ha="right", fontsize=8, color=_COLOR_MUTED)
        _style(ax, f"SHAP theo giá trị: {feature}", feature)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    return fig
