import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from propensity.viz.slide_style import (
    BAND,
    GRAY_BAR,
    GRAY_TEXT,
    INK,
    RED,
    SLIDE_FULL,
    fmt_num,
    fmt_pct,
    hide_value_axis,
    set_slide_style,
)

set_slide_style()

# Data for 3 examples
data = [
    {
        "factor": "Đổ xăng",
        "low_lbl": "Chưa từng đổ xăng",
        "high_lbl": "Đã từng đổ xăng",
        "obs_low": 0.4458,
        "obs_high": 0.6439,
        "exp_low": 0.4493,
        "exp_high": 0.6393,
        "raw_gap": 19.8,
        "remaining": 0.8,
    },
    {
        "factor": "Mua nhiều loại hàng",
        "low_lbl": "20% ít loại nhất",
        "high_lbl": "20% nhiều loại nhất",
        "obs_low": 0.3964,
        "obs_high": 0.5848,
        "exp_low": 0.4063,
        "exp_high": 0.5776,
        "raw_gap": 18.8,
        "remaining": 1.7,
    },
    {
        "factor": "Dùng coupon hãng",
        "low_lbl": "Chưa từng dùng",
        "high_lbl": "Đã từng dùng",
        "obs_low": 0.3975,
        "obs_high": 0.6412,
        "exp_low": 0.4105,
        "exp_high": 0.6305,
        "raw_gap": 24.4,
        "remaining": 2.4,
    },
]

# ==============================================================================
# PROTOTYPE 1: 3-Panel Side-by-Side Widescreen: "The Collapse" (Chênh thô -> Sau R x F)
# ==============================================================================
fig1, axes1 = plt.subplots(1, 3, figsize=SLIDE_FULL, sharey=True)
fig1.subplots_adjust(left=0.08, right=0.95, top=0.82, bottom=0.18, wspace=0.25)

for ax, d in zip(axes1, data):
    x = [0, 1]
    gaps = [d["raw_gap"], d["remaining"]]
    
    # Shaded indifference zone (< 3 pp)
    ax.axhspan(0, 3, color=BAND, alpha=0.9, zorder=1)
    
    # Bars
    bar_colors = [GRAY_BAR, INK]
    bars = ax.bar(x, gaps, width=0.52, color=bar_colors, edgecolor="white", lw=1.5, zorder=2)
    
    # Numbers on bars
    ax.text(0, d["raw_gap"] + 0.8, f"+{fmt_num(d['raw_gap'], 1)} điểm", ha="center", va="bottom", fontsize=13, fontweight="bold", color=GRAY_TEXT)
    ax.text(1, d["remaining"] + 0.8, f"+{fmt_num(d['remaining'], 1)} điểm", ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
    
    # Reduction arrow
    pct_drop = int(round((1 - d["remaining"] / d["raw_gap"]) * 100))
    ax.annotate(
        f"Giảm {pct_drop}%",
        xy=(1, d["remaining"] + 3.0),
        xytext=(0.5, d["raw_gap"] * 0.65),
        fontsize=11.5,
        fontweight="bold",
        color=RED,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=RED, lw=2, connectionstyle="arc3,rad=-0.2"),
        zorder=5,
    )
    
    # X axis
    ax.set_xticks(x)
    ax.set_xticklabels(["So trực tiếp\n(Chênh lệch thô)", "Sau khi tính\nnhịp mua (R × F)"], fontsize=11.5, color=INK)
    
    # Factor title
    ax.set_title(d["factor"], loc="center", fontsize=15, fontweight="bold", color=INK, pad=15)
    
    hide_value_axis(ax)
    ax.grid(False)

# Add y-axis label and threshold note on first axis
axes1[0].set_ylim(0, 30)
axes1[0].text(-0.35, 1.5, "Vùng không đáng kể (< 3 điểm)", fontsize=10.5, fontstyle="italic", color=RED, va="center", ha="right", clip_on=False)

fig1.savefig("reports/slides/proto1_collapse.png", dpi=200, bbox_inches="tight")
plt.close(fig1)
print("Saved proto1_collapse.png")

# ==============================================================================
# PROTOTYPE 2: 3-Panel Side-by-Side Widescreen: Grouped Bars (Observed vs Expected)
# ==============================================================================
fig2, axes2 = plt.subplots(1, 3, figsize=SLIDE_FULL, sharey=True)
fig2.subplots_adjust(left=0.08, right=0.95, top=0.82, bottom=0.20, wspace=0.25)

for ax, d in zip(axes2, data):
    x_indices = np.array([0, 1.2])
    w = 0.38
    
    # Bars: Observed (INK) vs Expected R x F (GRAY_BAR)
    b_obs = ax.bar(x_indices - w/2, [d["obs_low"]*100, d["obs_high"]*100], width=w, color=INK, label="Thực tế", edgecolor="white", lw=1.5, zorder=2)
    b_exp = ax.bar(x_indices + w/2, [d["exp_low"]*100, d["exp_high"]*100], width=w, color=GRAY_BAR, label="Dự đoán từ R × F", edgecolor="white", lw=1.5, zorder=2)
    
    # Labels on bars
    ax.text(x_indices[0] - w/2, d["obs_low"]*100 + 1.2, fmt_pct(d["obs_low"]*100, 1), ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=INK)
    ax.text(x_indices[0] + w/2, d["exp_low"]*100 + 1.2, fmt_pct(d["exp_low"]*100, 1), ha="center", va="bottom", fontsize=11.5, color=GRAY_TEXT)
    
    ax.text(x_indices[1] - w/2, d["obs_high"]*100 + 1.2, fmt_pct(d["obs_high"]*100, 1), ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=INK)
    ax.text(x_indices[1] + w/2, d["exp_high"]*100 + 1.2, fmt_pct(d["exp_high"]*100, 1), ha="center", va="bottom", fontsize=11.5, color=GRAY_TEXT)
    
    # X axis
    ax.set_xticks(x_indices)
    ax.set_xticklabels([d["low_lbl"], d["high_lbl"]], fontsize=11.5, color=INK)
    
    # Subtitle note
    ax.text(0.5, -0.16, f"Chênh thô: {fmt_num(d['raw_gap'], 1)} điểm → Sau R×F: {fmt_num(d['remaining'], 1)} điểm", transform=ax.transAxes, ha="center", va="top", fontsize=11, color=GRAY_TEXT, fontweight="bold")
    
    # Factor title
    ax.set_title(d["factor"], loc="center", fontsize=15, fontweight="bold", color=INK, pad=15)
    
    hide_value_axis(ax)
    ax.grid(False)

axes2[0].set_ylim(0, 78)

# Unified Legend on top
handles, labels = axes2[0].get_legend_handles_labels()
fig2.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=2, frameon=False, fontsize=12)

fig2.savefig("reports/slides/proto2_grouped.png", dpi=200, bbox_inches="tight")
plt.close(fig2)
print("Saved proto2_grouped.png")
