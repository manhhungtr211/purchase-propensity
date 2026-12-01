"""Biểu đồ lịch sử mua / Recency theo từng ngành hàng so với tỷ lệ quay lại 7 ngày (mỗi hình một biểu đồ)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from propensity.viz.style import ACCENT, PRIMARY, REF, set_style

_PALETTE = [PRIMARY, "#0D9488", "#D97706", "#7C3AED", ACCENT, "#475569"]


def _finish(ax: plt.Axes, title: str, xlabel: str) -> None:
    ax.set_ylim(0, 100)
    ax.set_ylabel("Tỷ lệ quay lại trong 7 ngày (%)")
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.set_title(title, fontweight="bold", pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#EEF2F6", lw=0.8)
    ax.grid(axis="x", visible=False)


def plot_department_purchase_vs_none(
    tbl: pd.DataFrame, title: str, window_label: str = "30 ngày qua"
) -> plt.Figure:
    """Mỗi ngành một cặp cột: có mua (đậm) vs không mua (xám) trong cửa sổ; ghi chênh (điểm %)."""
    set_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=140)
    x = np.arange(len(tbl))
    w = 0.36
    has = tbl["rate_has"].to_numpy(dtype=float) * 100
    no = tbl["rate_no"].to_numpy(dtype=float) * 100
    ax.bar(x - w / 2, np.nan_to_num(has), width=w, color=PRIMARY, edgecolor="white", label=f"Có mua trong {window_label}")
    ax.bar(x + w / 2, np.nan_to_num(no), width=w, color="#CBD5E1", edgecolor="white", label=f"Không mua trong {window_label}")
    for i, (h, n, g) in enumerate(zip(has, no, tbl["gap_pp"].to_numpy(dtype=float))):
        if not np.isnan(h):
            ax.text(i - w / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold", color=PRIMARY)
        if not np.isnan(n):
            ax.text(i + w / 2, n + 1.4, f"{n:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#475569")
        top = np.nanmax([h, n]) if not (np.isnan(h) and np.isnan(n)) else 0
        txt = f"chênh +{g:.1f} điểm" if not np.isnan(g) else "n quá nhỏ"
        ax.text(i, top + 8, txt, ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{d}\n(có {int(a):,} · không {int(b):,})" for d, a, b in zip(tbl["department"], tbl["n_has"], tbl["n_no"])],
        fontsize=9.2,
    )
    _finish(ax, title, "")
    ax.set_title(title, fontweight="bold", pad=34)
    ax.set_ylim(0, 108)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9.4)
    fig.tight_layout()
    return fig


def _spread_labels(ys: list[float], min_gap: float) -> list[float]:
    """Dịch các nhãn theo trục y để cách nhau tối thiểu ``min_gap`` (giữ nguyên thứ tự)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [ys[i] for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + min_gap)
    shift = (np.mean([ys[i] for i in order]) - np.mean(pos)) if pos else 0.0
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k] + shift
    return out


def plot_department_recency_lines(
    tbl: pd.DataFrame, title: str, xlabel: str, overall_rate: float | None = None
) -> plt.Figure:
    """Mỗi ngành một đường: tỷ lệ quay lại theo số ngày từ lần mua ngành đó gần nhất."""
    set_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=140)
    labels = list(dict.fromkeys(tbl["group"].astype(str)))
    x = np.arange(len(labels))
    ends: dict[int, list[tuple[float, float, str]]] = {0: [], len(labels) - 1: []}
    for j, (dept, sub) in enumerate(tbl.groupby("department", sort=False)):
        sub = sub.set_index(sub["group"].astype(str)).reindex(labels)
        ys = sub["rate"].to_numpy(dtype=float) * 100
        col = _PALETTE[j % len(_PALETTE)]
        valid = ~np.isnan(ys)
        spread = ys[valid][0] - ys[valid][-1] if valid.sum() >= 2 else np.nan
        lab = f"{dept} (biên độ {spread:.1f}đ)" if not np.isnan(spread) else dept
        ax.plot(x, ys, marker="o", lw=2.3, ms=6.5, color=col, markeredgecolor="white", label=lab)
        for xi in ends:
            if not np.isnan(ys[xi]):
                ends[xi].append((ys[xi], j, col))
    for xi, items in ends.items():
        if not items:
            continue
        ys_ = [v for v, _, _ in items]
        placed = _spread_labels(ys_, 3.6)
        for (v, _, col), py in zip(items, placed):
            side = -1 if xi == 0 else 1
            ax.text(xi + side * 0.09, py, f"{v:.1f}%", ha="right" if xi == 0 else "left", va="center",
                    fontsize=8.8, fontweight="bold", color=col)
    if overall_rate is not None:
        ax.axhline(overall_rate * 100, color=REF, ls="--", lw=1.3, label=f"Trung bình Train ({overall_rate * 100:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.6)
    ax.set_xlim(-0.55, len(labels) - 0.45)
    _finish(ax, title, xlabel)
    ax.legend(loc="lower left", frameon=False, fontsize=8.8)
    fig.tight_layout()
    return fig
