"""Visualization functions for promotion and marketing campaign analytics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

from propensity.eda.style import (
    COLOR_PRIMARY,
    TEXT_PRIMARY,
    set_style,
)


def plot_department_promo(dept: pd.DataFrame) -> plt.Figure:
    """Plot horizontal ranked bar chart of promotion spend share by department with spend share annotations."""
    set_style()
    df = dept.sort_values("promo_spend_share", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, max(5.0, len(df) * 0.42)), constrained_layout=True)
    y_pos = np.arange(len(df))

    bars = ax.barh(y_pos, df["promo_spend_share"] * 100.0, color=COLOR_PRIMARY, height=0.65, zorder=3)

    # Annotations: Promo % and Spend share %
    for bar, (_, row) in zip(bars, df.iterrows()):
        val = row["promo_spend_share"] * 100.0
        sp_share = row["spend_share"] * 100.0
        ax.text(
            val + 0.8, bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}% (Chiếm {sp_share:.1f}% doanh số)",
            va="center", ha="left", fontsize=8.5, fontweight="semibold", color=TEXT_PRIMARY
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["department"], fontsize=9.5, fontweight="semibold")
    ax.xaxis.set_major_formatter(ticker.PercentFormatter(decimals=0))
    ax.set_xlabel("Tỷ trọng chi tiêu hàng có giảm giá (Promo Spend Share %)", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_title(
        "Mức Độ Phụ Thuộc Giảm Giá Theo Ngành Hàng (Q6: Department Promotion Share)\n"
        "[Sắp xếp giảm dần theo mức độ săn đón khuyến mãi]",
        fontsize=12, fontweight="bold", pad=12
    )
    ax.set_xlim(0, max(60.0, float(df["promo_spend_share"].max() * 100.0) + 18.0))
    return fig


