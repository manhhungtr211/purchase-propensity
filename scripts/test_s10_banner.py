import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from propensity.viz.slide_style import (
    GRAY_BAR,
    INK,
    RED,
    SLIDE_FULL,
    fmt_num,
    fmt_pct,
    hide_value_axis,
    set_slide_style,
)

set_slide_style()
fig, ax = plt.subplots(figsize=SLIDE_FULL)

df = pd.DataFrame({
    "label_vn": ["Mua dày hơn", "Đều đặn", "Hơi thưa", "Mua thưa hẳn"],
    "observed": [0.6455, 0.6828, 0.5330, 0.4389],
    "expected": [0.5754, 0.6457, 0.5290, 0.5114],
    "excess_pp": [7.01, 3.71, 0.40, -7.25],
    "n_households": [2206, 2378, 2337, 2358],
})

x = np.arange(len(df))
width = 0.52
bar_colors = [RED if i == 3 else GRAY_BAR for i in range(len(df))]
bars = ax.bar(x, df["observed"] * 100.0, width=width, color=bar_colors, edgecolor="white", lw=1.5, zorder=2)

for i, row in df.iterrows():
    exp_pct = row["expected"] * 100.0
    obs_pct = row["observed"] * 100.0
    exc = row["excess_pp"]
    ax.plot([i - width / 2.0, i + width / 2.0], [exp_pct, exp_pct], color=INK, lw=3.2, zorder=4)
    text_color = "#FFFFFF" if bar_colors[i] == RED else INK
    sign_str = "+" if exc > 0 else ""
    y_text = obs_pct - 14.0 if obs_pct > 30 else obs_pct / 2.0
    exc_str = fmt_pct(exc, 1).replace("%", " pp")
    ax.text(i, y_text, f"{fmt_pct(obs_pct, 1)}\n({sign_str}{exc_str})", ha="center", va="center", fontsize=12, fontweight="bold", color=text_color, zorder=5)

exp_0 = df.iloc[0]["expected"] * 100.0
ax.text(0, exp_0 + 2.0, "Dự đoán", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=INK, zorder=5)

x_labels = [f"{row['label_vn']}\n(n = {fmt_num(row['n_households'])} hộ)" for _, row in df.iterrows()]
ax.set_xticks(x)
ax.set_xticklabels(x_labels, fontsize=12)
ax.set_ylim(0, 85)
hide_value_axis(ax, axis="y")

banner_text = "Thấp hơn dự đoán 7,3 điểm ở 100% thời điểm\n— kể cả khách vốn mua nhiều"
ax.annotate(
    banner_text,
    xy=(3, 51.5),
    xytext=(2.35, 72.0),
    fontsize=12,
    fontweight="bold",
    color=RED,
    ha="center",
    va="center",
    bbox=dict(
        boxstyle="round,pad=0.55,rounding_size=0.3",
        fc="#FDE8EA",
        ec=RED,
        lw=1.5,
        zorder=6,
    ),
    arrowprops=dict(
        arrowstyle="->",
        color=RED,
        lw=1.8,
        shrinkA=5,
        shrinkB=6,
        connectionstyle="arc3,rad=-0.15",
    ),
    zorder=6,
)

fig.savefig("reports/slides/test_banner_s10.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved test_banner_s10.png successfully")
