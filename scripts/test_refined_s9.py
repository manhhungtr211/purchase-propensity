import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from propensity.viz.slide_style import (
    BAND,
    GRAY_BAR,
    GRAY_TEXT,
    INK,
    RED,
    RED_LIGHT,
    SLIDE_FULL,
    fmt_num,
    fmt_pct,
    hide_value_axis,
    set_slide_style,
)

set_slide_style()

data = [
    {
        "factor": "Đổ xăng",
        "detail": "Chưa mua 44,6%  →  Đã mua 64,4%",
        "raw_gap": 19.8,
        "remaining": 0.8,
        "pct_drop": 96,
    },
    {
        "factor": "Mua nhiều loại hàng",
        "detail": "Ít loại (Q1) 39,6%  →  Nhiều loại (Q5) 58,5%",
        "raw_gap": 18.8,
        "remaining": 1.7,
        "pct_drop": 91,
    },
    {
        "factor": "Dùng coupon hãng",
        "detail": "Chưa dùng 39,8%  →  Đã dùng 64,1%",
        "raw_gap": 24.4,
        "remaining": 2.4,
        "pct_drop": 90,
    },
]

# ==============================================================================
# REFINED OPTION 1: 3-Panel Collapse
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=SLIDE_FULL, sharey=True)
fig.subplots_adjust(left=0.08, right=0.96, top=0.82, bottom=0.20, wspace=0.28)

for ax, d in zip(axes, data):
    # Indifference zone band
    ax.axhspan(0, 3, color=BAND, alpha=0.9, zorder=1)
    
    x = [0, 1]
    gaps = [d["raw_gap"], d["remaining"]]
    bars = ax.bar(x, gaps, width=0.48, color=[GRAY_BAR, INK], edgecolor="white", lw=2, zorder=2)
    
    gap_str = fmt_num(d["raw_gap"], 1)
    rem_str = fmt_num(d["remaining"], 1)
    ax.text(0, d["raw_gap"] + 0.8, f"+{gap_str} điểm", ha="center", va="bottom", fontsize=13, fontweight="bold", color=GRAY_TEXT)
    ax.text(1, d["remaining"] + 0.8, f"+{rem_str} điểm", ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
    
    # Curved drop arrow with percentage reduction
    ax.annotate(
        f"Giảm {d['pct_drop']}%\n(sụp đổ)",
        xy=(1, d["remaining"] + 2.8),
        xytext=(0.52, d["raw_gap"] * 0.65),
        fontsize=12,
        fontweight="bold",
        color=RED,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=RED, lw=2.2, connectionstyle="arc3,rad=-0.22"),
        zorder=5,
    )
    
    # X labels
    ax.set_xticks(x)
    ax.set_xticklabels(["So trực tiếp\n(Chênh lệch thô)", "Sau khi tính\nnhịp mua (R × F)"], fontsize=12, color=INK)
    
    # Title & Subtitle detail
    ax.set_title(d["factor"], loc="center", fontsize=16, fontweight="bold", color=INK, pad=16)
    ax.text(0.5, -0.22, d["detail"], transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color=GRAY_TEXT)
    
    hide_value_axis(ax)
    ax.grid(False)

axes[0].set_ylim(0, 31)
axes[0].text(-0.35, 1.5, "Vùng không đáng kể (< 3 điểm)", fontsize=11, fontstyle="italic", color=RED, va="center", ha="right", clip_on=False)

fig.savefig("reports/slides/S9_refined_collapse.png", dpi=200, bbox_inches="tight")
fig.savefig("reports/slides/S9_refined_collapse.svg", bbox_inches="tight")
plt.close(fig)
print("Saved S9_refined_collapse")
