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
        "low_lbl": "Chưa mua xăng",
        "high_lbl": "Đã từng mua xăng",
        "obs_low": 44.6,
        "obs_high": 64.4,
        "exp_low": 44.9,
        "exp_high": 63.9,
        "raw_gap": 19.8,
        "remaining": 0.8,
        "pct_drop": 96,
    },
    {
        "factor": "Mua nhiều loại hàng",
        "low_lbl": "Ít loại nhất (Q1)",
        "high_lbl": "Nhiều loại nhất (Q5)",
        "obs_low": 39.6,
        "obs_high": 58.5,
        "exp_low": 40.6,
        "exp_high": 57.8,
        "raw_gap": 18.8,
        "remaining": 1.7,
        "pct_drop": 91,
    },
    {
        "factor": "Dùng coupon hãng",
        "low_lbl": "Chưa từng dùng",
        "high_lbl": "Đã từng dùng",
        "obs_low": 39.8,
        "obs_high": 64.1,
        "exp_low": 41.1,
        "exp_high": 63.1,
        "raw_gap": 24.4,
        "remaining": 2.4,
        "pct_drop": 90,
    },
]

# ==============================================================================
# OPTION 1: 3-Panel Collapse (Direct comparison of Gap before vs after)
# ==============================================================================
fig1, axes1 = plt.subplots(1, 3, figsize=SLIDE_FULL, sharey=True)
fig1.subplots_adjust(left=0.08, right=0.96, top=0.85, bottom=0.18, wspace=0.28)

for ax, d in zip(axes1, data):
    ax.axhspan(0, 3, color=BAND, alpha=0.9, zorder=1)
    
    x = [0, 1]
    gaps = [d["raw_gap"], d["remaining"]]
    bars = ax.bar(x, gaps, width=0.50, color=[GRAY_BAR, INK], edgecolor="white", lw=2, zorder=2)
    
    gap_str = fmt_num(d["raw_gap"], 1)
    rem_str = fmt_num(d["remaining"], 1)
    ax.text(0, d["raw_gap"] + 0.8, f"+{gap_str} điểm", ha="center", va="bottom", fontsize=13, fontweight="bold", color=GRAY_TEXT)
    ax.text(1, d["remaining"] + 0.8, f"+{rem_str} điểm", ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)
    
    ax.annotate(
        f"Giảm {d['pct_drop']}%\n(sụp đổ)",
        xy=(1, d["remaining"] + 2.5),
        xytext=(0.52, d["raw_gap"] * 0.65),
        fontsize=11.5,
        fontweight="bold",
        color=RED,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=RED, lw=2.2, connectionstyle="arc3,rad=-0.22"),
        zorder=5,
    )
    
    ax.set_xticks(x)
    ax.set_xticklabels(["So trực tiếp\n(Chênh lệch thô)", "Sau khi tính\nnhịp mua (R × F)"], fontsize=12, color=INK)
    ax.set_title(d["factor"], loc="center", fontsize=16, fontweight="bold", color=INK, pad=16)
    hide_value_axis(ax)
    ax.grid(False)

axes1[0].set_ylim(0, 31)
axes1[0].text(-0.35, 1.5, "Vùng không đáng kể (< 3 điểm)", fontsize=11, fontstyle="italic", color=RED, va="center", ha="right", clip_on=False)
fig1.savefig("reports/slides/opt1_collapse.png", dpi=200, bbox_inches="tight")
plt.close(fig1)

# ==============================================================================
# OPTION 2: Focused 3-Factor Dumbbell (Horizontal)
# ==============================================================================
fig2, ax2 = plt.subplots(figsize=SLIDE_FULL)
fig2.subplots_adjust(left=0.20, right=0.92, top=0.82, bottom=0.18)

y_pos = np.arange(len(data))
ax2.axvspan(0, 3, color=BAND, alpha=0.9, zorder=1)
ax2.text(1.5, -0.45, "Vùng không đáng kể (< 3 điểm)", fontsize=11, fontstyle="italic", color=RED, ha="center", va="top")

for i, d in enumerate(data):
    raw_str = fmt_num(d["raw_gap"], 1)
    rem_str = fmt_num(d["remaining"], 1)
    # Dumbbell line
    ax2.plot([d["remaining"], d["raw_gap"]], [i, i], color=GRAY_BAR, lw=4, zorder=2)
    # Raw dot
    ax2.scatter(d["raw_gap"], i, color=GRAY_BAR, s=160, edgecolor="white", lw=1.5, zorder=3)
    ax2.text(d["raw_gap"] + 0.7, i, f"+{raw_str} điểm", va="center", ha="left", fontsize=13, fontweight="bold", color=GRAY_TEXT)
    # Remaining dot
    ax2.scatter(d["remaining"], i, color=INK, s=160, edgecolor="white", lw=1.5, zorder=4)
    ax2.text(d["remaining"] - 0.7, i, f"+{rem_str} điểm", va="center", ha="right", fontsize=13, fontweight="bold", color=INK)
    # Drop badge
    mid_x = (d["raw_gap"] + d["remaining"]) / 2
    ax2.text(mid_x, i + 0.18, f"Giảm {d['pct_drop']}%", ha="center", va="bottom", fontsize=12, fontweight="bold", color=RED)

ax2.set_yticks(y_pos)
ax2.set_yticklabels([d["factor"] for d in data], fontsize=14, fontweight="bold", color=INK)
ax2.set_xlim(-2, 30)
ax2.set_ylim(-0.6, 2.6)

# Direct labels at top
ax2.text(22, 2.55, "So trực tiếp\n(Chênh lệch thô)", ha="center", va="bottom", fontsize=12, fontweight="bold", color=GRAY_TEXT)
ax2.text(1.5, 2.55, "Sau khi tính\nnhịp mua (R × F)", ha="center", va="bottom", fontsize=12, fontweight="bold", color=INK)

hide_value_axis(ax2, axis="y")
ax2.set_xlabel("Chênh lệch tỷ lệ quay lại (điểm %)", fontsize=12, color=GRAY_TEXT, labelpad=8)
fig2.savefig("reports/slides/opt2_dumbbell.png", dpi=200, bbox_inches="tight")
plt.close(fig2)

print("Generated opt1 and opt2 successfully")
