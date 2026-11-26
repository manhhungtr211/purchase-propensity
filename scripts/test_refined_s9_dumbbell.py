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
    hide_value_axis,
    set_slide_style,
)

set_slide_style()

data = [
    {
        "factor": "Đổ xăng",
        "detail": "Chưa mua 44,6% → Đã mua 64,4%",
        "raw_gap": 19.8,
        "remaining": 0.8,
        "pct_drop": 96,
    },
    {
        "factor": "Mua nhiều loại hàng",
        "detail": "Ít loại (Q1) 39,6% → Nhiều loại (Q5) 58,5%",
        "raw_gap": 18.8,
        "remaining": 1.7,
        "pct_drop": 91,
    },
    {
        "factor": "Dùng coupon hãng",
        "detail": "Chưa dùng 39,8% → Đã dùng 64,1%",
        "raw_gap": 24.4,
        "remaining": 2.4,
        "pct_drop": 90,
    },
]

# Sort by raw gap ascending
data = sorted(data, key=lambda d: d["raw_gap"])

fig, ax = plt.subplots(figsize=SLIDE_FULL)
fig.subplots_adjust(left=0.24, right=0.92, top=0.84, bottom=0.16)

y_pos = np.arange(len(data))

# Shaded band for indifference zone
ax.axvspan(0, 3, color=BAND, alpha=0.9, zorder=1)
ax.text(1.5, -0.45, "Vùng không đáng kể (< 3 điểm)", fontsize=11.5, fontstyle="italic", color=RED, ha="center", va="top")

for i, d in enumerate(data):
    raw_str = fmt_num(d["raw_gap"], 1)
    rem_str = fmt_num(d["remaining"], 1)
    
    # Connecting bar
    ax.plot([d["remaining"], d["raw_gap"]], [i, i], color=GRAY_BAR, lw=4.5, zorder=2)
    
    # Arrow head pointing from raw to remaining
    ax.annotate(
        "",
        xy=(d["remaining"] + 0.3, i),
        xytext=(d["raw_gap"] - 0.3, i),
        arrowprops=dict(arrowstyle="->", color=RED, lw=2.5, mutation_scale=18),
        zorder=3,
    )
    
    # Raw dot
    ax.scatter(d["raw_gap"], i, color=GRAY_BAR, s=180, edgecolor="white", lw=2, zorder=4)
    ax.text(d["raw_gap"] + 0.8, i, f"+{raw_str} điểm", va="center", ha="left", fontsize=13, fontweight="bold", color=GRAY_TEXT)
    
    # Remaining dot
    ax.scatter(d["remaining"], i, color=INK, s=180, edgecolor="white", lw=2, zorder=4)
    ax.text(d["remaining"] - 0.8, i, f"+{rem_str} điểm", va="center", ha="right", fontsize=13, fontweight="bold", color=INK)
    
    # Badge drop
    mid_x = (d["raw_gap"] + d["remaining"]) / 2
    ax.text(mid_x, i + 0.16, f"Giảm {d['pct_drop']}% (sụp đổ)", ha="center", va="bottom", fontsize=12, fontweight="bold", color=RED)
    
    # Detail subtitle below factor name
    # We can put detail on the y-axis label
    
y_labels = [f"{d['factor']}\n({d['detail']})" for d in data]
ax.set_yticks(y_pos)
ax.set_yticklabels(y_labels, fontsize=12, fontweight="bold", color=INK)
ax.set_xlim(-3, 31)
ax.set_ylim(-0.6, 2.7)

# Direct column headers at top
ax.text(22, 2.55, "So trực tiếp\n(Chênh lệch thô)", ha="center", va="bottom", fontsize=13, fontweight="bold", color=GRAY_TEXT)
ax.text(1.5, 2.55, "Sau khi tính\nnhịp mua (R × F)", ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)

hide_value_axis(ax, axis="y")
ax.set_xlabel("Chênh lệch tỷ lệ quay lại giữa 2 nhóm (điểm %)", fontsize=12, color=GRAY_TEXT, labelpad=8)

fig.savefig("reports/slides/S9_refined_dumbbell.png", dpi=200, bbox_inches="tight")
fig.savefig("reports/slides/S9_refined_dumbbell.svg", bbox_inches="tight")
plt.close(fig)
print("Saved S9_refined_dumbbell")
