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
_VALUE_CMAP: Final = LinearSegmentedColormap.from_list("low_high", ["#1E40AF", "#E5E7EB", "#DC2626"])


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
    result: ShapResult, x: pd.DataFrame, top: int = 10, max_points: int = 4000, seed: int = 42
) -> Figure:
    """One row per top feature, one dot per household-cutoff, colour = feature value (low -> high)."""
    values = result.values
    order = values.abs().mean().sort_values(ascending=False).index[:top][::-1]
    rng = np.random.default_rng(seed)
    idx = values.index if len(values) <= max_points else rng.choice(values.index, max_points, replace=False)
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(order) + 1.8), dpi=150)
    for y, col in enumerate(order):
        shap = values.loc[idx, col].to_numpy()
        feat = x.loc[idx, col]
        if isinstance(feat.dtype, pd.CategoricalDtype):
            color = np.full(len(feat), 0.5)
        else:
            color = feat.astype("float64").rank(pct=True).fillna(0.5).to_numpy()
        jitter = rng.uniform(-0.3, 0.3, size=len(shap))
        ax.scatter(shap, y + jitter, c=color, cmap=_VALUE_CMAP, vmin=0, vmax=1, s=4, alpha=0.6, linewidths=0)
    ax.set_yticks(range(len(order)), order)
    ax.axvline(0, color=_COLOR_MUTED, linewidth=1)
    _style(ax, "Phân bố SHAP theo household (màu: giá trị feature thấp → cao)", "SHAP (log-odds)")
    sm = plt.cm.ScalarMappable(cmap=_VALUE_CMAP, norm=plt.Normalize(0, 1))
    bar = fig.colorbar(sm, ax=ax, pad=0.01, fraction=0.03)
    bar.set_ticks([0, 1], labels=["thấp", "cao"])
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
