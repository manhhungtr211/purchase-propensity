"""Slide-ready figure generation conforming to Storytelling with Data and presentation rules.

Rules applied across all 13 slide figures:
- 1 idea per slide, headlines placed on Canva.
- Values on bars -> hide value axis and grid (hide_value_axis).
- Monochromatic / Selective Focus: GRAY_BAR for context, RED for slide focal point.
- Direct labeling replaces legend boxes.
- Linear scale 1–30 for S5 cumulative with red shaded area under <=7 days.
- Vietnamese number formatting: decimal comma (53,1%), thousands dot (2.500).
- Single axis per figure, zero twinx, zero suptitle.
"""

from __future__ import annotations

import textwrap
from typing import Any, Final, Sequence
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from propensity.viz.slide_style import (
    BAND,
    GRAY_BAR,
    GRAY_TEXT,
    INK,
    NAVY,
    RED,
    RED_LIGHT,
    SLIDE_FULL,
    SLIDE_HALF,
    SLIDE_THIRD,
    annotate_point,
    direct_label,
    fmt_money,
    fmt_num,
    fmt_pct,
    hide_value_axis,
    pct_axis,
    set_slide_style,
    thousands_axis,
)


def table_coverage(
    tx: pd.DataFrame,
    campaign_table: pd.DataFrame,
    coupon_redempt: pd.DataFrame,
    hh_demographic: pd.DataFrame,
    total_hh: int = 2500,
) -> pd.DataFrame:
    """Calculate household coverage count and percentage across core and secondary tables."""
    def _get_hh_count(df: pd.DataFrame) -> int:
        for c in ["household_key", "HOUSEHOLD_KEY"]:
            if c in df.columns:
                return int(df[c].nunique())
        for c in df.columns:
            if c.lower() == "household_key":
                return int(df[c].nunique())
        raise ValueError("Không tìm thấy cột household_key trong bảng")

    rows = [
        {"table_name": "Giao dịch (Transaction)", "n_households": _get_hh_count(tx)},
        {"table_name": "Chiến dịch (Campaign)", "n_households": _get_hh_count(campaign_table)},
        {"table_name": "Nhân khẩu học (Demographic)", "n_households": _get_hh_count(hh_demographic)},
        {"table_name": "Coupon đã đổi (Coupon redempt)", "n_households": _get_hh_count(coupon_redempt)},
    ]
    res = pd.DataFrame(rows)
    res["pct_households"] = (res["n_households"] / total_hh) * 100.0
    return res.sort_values("pct_households", ascending=False).reset_index(drop=True)


def ipt_gap_distribution(
    purchase_days: pd.DataFrame | pd.Series | np.ndarray,
) -> pd.Series:
    """Extract consecutive purchase day gaps (gap >= 1) per household."""
    if isinstance(purchase_days, pd.Series):
        gaps = purchase_days.dropna()
    elif isinstance(purchase_days, np.ndarray):
        gaps = pd.Series(purchase_days).dropna()
    elif isinstance(purchase_days, pd.DataFrame):
        if "gap" in purchase_days.columns:
            gaps = purchase_days["gap"].dropna()
        elif "household_key" in purchase_days.columns and "DAY" in purchase_days.columns:
            sub = (
                purchase_days[["household_key", "DAY"]]
                .drop_duplicates()
                .sort_values(["household_key", "DAY"])
            )
            gaps = sub.groupby("household_key")["DAY"].diff().dropna()
        else:
            raise ValueError("DataFrame phải chứa cột 'gap' hoặc ('household_key', 'DAY')")
    else:
        raise ValueError(f"Định dạng không được hỗ trợ: {type(purchase_days)}")

    # Gaps between distinct purchase days must be >= 1
    gaps = gaps[gaps >= 1].astype(float).reset_index(drop=True)
    return gaps


# ==============================================================================
# Slide Figures: Core Story (V1, V2, V3)
# ==============================================================================

def fig_v1(
    cells: pd.DataFrame,
    highlight: tuple[str, str] | list[tuple[str, str]] | None = None,
) -> plt.Figure:
    """S8_rf_heatmap: 2D R x F baseline matrix heatmap.

    Storytelling update:
    - Thang màu xám toàn bộ: #F8FAFC -> #CBD5E1 -> #475569.
    - Chuẩn hoá màu Normalize(0, 1).
    - Viền đỏ (edgecolor=RED, lw=3.0) bao quanh 3 ô: 10,4%, 91,7% và 12,5%.
    - Chữ số trong 3 ô này được định dạng đỏ nổi bật (bold RED, fontsize 16), có stroke trắng nếu nền xám đậm.
    - Chú thích 3 ô đặt ngay bên cạnh heatmap (bên phải):
      + 91,7% · Cao nhất (Mua gần đây 1–7 ngày và đều đặn)
      + 10,4% · Thấp nhất (Mua rất thưa ≤ 0,30 và vắng > 30 ngày)
      + 12,5% · Đã giãn nhịp (Từng mua đều nhưng vắng > 30 ngày)
    - Thanh màu ngang mảnh dưới hình dạng xám với vạch ở 0%, 50%, 100%.
    - Dòng chú thích dưới hình 'Mỗi ô có ít nhất N hộ' nếu mọi ô >= 50 hộ.
    """
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_FULL)

    # Filter out short history and ensure standard order
    df = cells[cells["f_bin"].astype(str) != "Lịch sử ngắn (<28d)"].copy()
    r_order = ["1–7", "8–14", "15–30", "31+"]
    f_order = ["≤ 0,30", "0,30–0,57", "0,57–0,96", "0,96–1,52", "> 1,52"]

    r_map = {"1-7": "1–7", "8-14": "8–14", "15-30": "15–30"}
    f_map = {
        "≤ 0.30": "≤ 0,30",
        "0.30–0.57": "0,30–0,57",
        "0.57–0.96": "0,57–0,96",
        "0.96–1.52": "0,96–1,52",
        "> 1.52": "> 1,52",
        "<= 0.30": "≤ 0,30",
        "<= 0,30": "≤ 0,30",
    }
    df["r_bin_vn"] = df["r_bin"].astype(str).map(lambda x: r_map.get(x, x))
    df["f_bin_vn"] = df["f_bin"].astype(str).map(lambda x: f_map.get(x, x))

    matrix = df.pivot(index="r_bin_vn", columns="f_bin_vn", values="rate").reindex(
        index=r_order, columns=f_order
    )

    # 1. Thang màu xám toàn bộ: #F8FAFC -> #CBD5E1 -> #475569
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "rf_gray_seq", ["#F8FAFC", "#CBD5E1", "#475569"]
    )
    # 2. Chuẩn hoá màu Normalize(0, 1)
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)

    im = ax.imshow(matrix.values, cmap=cmap, norm=norm, aspect="auto")

    # Xác định các ô cần highlight: mặc định là 3 ô 91,7%, 10,4%, 12,5%
    default_highlights = [
        ("1–7", "> 1.52"),   # 91,7%
        ("31+", "<= 0.30"),  # 10,4%
        ("31+", "> 1.52"),   # 12,5%
    ]
    is_default = False
    if highlight is None:
        target_highlights = default_highlights
        is_default = True
    elif isinstance(highlight, tuple) and len(highlight) == 2 and isinstance(highlight[0], str):
        target_highlights = [highlight]
    elif isinstance(highlight, list):
        target_highlights = highlight
        if len(highlight) == 3:
            is_default = True
    else:
        raise ValueError(f"Tham số highlight không hợp lệ: {highlight}")

    hl_info = []
    for raw_r, raw_f in target_highlights:
        hl_r = r_map.get(str(raw_r), str(raw_r))
        hl_f = f_map.get(str(raw_f), str(raw_f))
        if hl_r not in r_order or hl_f not in f_order:
            raise ValueError(
                f"Nhãn highlight không hợp lệ: highlight=({raw_r}, {raw_f}) -> ({hl_r}, {hl_f}) không nằm trong ma trận R x F"
            )
        r_idx = r_order.index(hl_r)
        f_idx = f_order.index(hl_f)
        val = matrix.iloc[r_idx, f_idx]
        if np.isnan(val):
            raise ValueError(f"Ô highlight ({hl_r}, {hl_f}) không có dữ liệu (NaN)")
        hl_info.append((r_idx, f_idx, hl_r, hl_f, val))

    hl_coords = {(r, f) for r, f, _, _, _ in hl_info}

    # 3. Cell text annotations:
    for r_idx in range(len(r_order)):
        for f_idx in range(len(f_order)):
            val = matrix.iloc[r_idx, f_idx]
            if np.isnan(val):
                continue
            pct_text = fmt_pct(val, 1, is_ratio=True)
            rgba = cmap(norm(val))
            # Perceived luminance: 0.299*R + 0.587*G + 0.114*B
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]

            if (r_idx, f_idx) in hl_coords:
                # 3 ô highlight: chữ đỏ nổi bật, font lớn hơn và đậm
                txt = ax.text(
                    f_idx,
                    r_idx,
                    pct_text,
                    ha="center",
                    va="center",
                    fontsize=16,
                    fontweight="bold",
                    color=RED,
                )
                if lum < 0.55:
                    import matplotlib.patheffects as pe
                    txt.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white")])
            else:
                text_color = "#FFFFFF" if lum < 0.50 else INK
                ax.text(
                    f_idx,
                    r_idx,
                    pct_text,
                    ha="center",
                    va="center",
                    fontsize=14,
                    color=text_color,
                )

    # 4. Vẽ line đỏ bao quanh các ô highlight
    for r_idx, f_idx, _, _, _ in hl_info:
        rect = Rectangle(
            (f_idx - 0.5, r_idx - 0.5),
            1,
            1,
            fill=False,
            edgecolor=RED,
            lw=3.0,
            zorder=5,
        )
        ax.add_patch(rect)

    # 5. Gắn nhãn chú thích trong ô bo viền cong, có mũi tên trỏ vào ô số
    x_note = len(f_order) - 0.5 + 0.35

    if is_default:
        # Ô 91,7% (r_idx=0, f_idx=4)
        val_917 = matrix.iloc[0, 4]
        rate_str_917 = fmt_pct(val_917, 1, is_ratio=True)
        ax.annotate(
            f"{rate_str_917} · Cao nhất\nMua gần đây (1–7 ngày) và đều đặn",
            xy=(4, 0),
            xytext=(x_note, 0.0),
            fontsize=11.5,
            fontweight="bold",
            color=INK,
            va="center",
            ha="left",
            bbox=dict(
                boxstyle="round,pad=0.5,rounding_size=0.3",
                fc="#FFFFFF",
                ec=RED,
                lw=1.5,
                zorder=10,
            ),
            arrowprops=dict(
                arrowstyle="->",
                color=RED,
                lw=1.8,
                shrinkA=3,
                shrinkB=8,
                mutation_scale=15,
            ),
            zorder=10,
            clip_on=False,
        )

        # Ô 10,4% (r_idx=3, f_idx=0): Đặt trên heatmap, mũi tên trỏ xuống ô (0, 3)
        val_104 = matrix.iloc[3, 0]
        rate_str_104 = fmt_pct(val_104, 1, is_ratio=True)
        ax.annotate(
            f"{rate_str_104} · Thấp nhất\nMua rất thưa (≤ 0,30) và vắng > 30 ngày",
            xy=(0, 3),
            xytext=(0.7, 1.8),
            fontsize=11.5,
            fontweight="bold",
            color=INK,
            va="center",
            ha="left",
            bbox=dict(
                boxstyle="round,pad=0.5,rounding_size=0.3",
                fc="#FFFFFF",
                ec=RED,
                lw=1.5,
                zorder=10,
            ),
            arrowprops=dict(
                arrowstyle="->",
                color=RED,
                lw=1.8,
                shrinkA=3,
                shrinkB=8,
                mutation_scale=15,
                connectionstyle="arc3,rad=-0.12",
            ),
            zorder=10,
            clip_on=False,
        )

        # Ô 12,5% (r_idx=3, f_idx=4)
        val_125 = matrix.iloc[3, 4]
        rate_str_125 = fmt_pct(val_125, 1, is_ratio=True)
        ax.annotate(
            f"{rate_str_125} · Đã giãn nhịp\nTừng mua đều nhưng vắng > 30 ngày\n(Median 44 ngày mới quay lại)",
            xy=(4, 3),
            xytext=(x_note, 3.0),
            fontsize=11.5,
            fontweight="bold",
            color=INK,
            va="center",
            ha="left",
            bbox=dict(
                boxstyle="round,pad=0.5,rounding_size=0.3",
                fc="#FFFFFF",
                ec=RED,
                lw=1.5,
                zorder=10,
            ),
            arrowprops=dict(
                arrowstyle="->",
                color=RED,
                lw=1.8,
                shrinkA=3,
                shrinkB=8,
                mutation_scale=15,
            ),
            zorder=10,
            clip_on=False,
        )
    else:
        # Trường hợp custom highlight
        for r_idx, f_idx, hl_r, hl_f, val in hl_info:
            rate_str = fmt_pct(val, 1, is_ratio=True)
            note_text = f"Từng mua đều, vắng > 30 ngày: {rate_str}"
            ax.annotate(
                note_text,
                xy=(f_idx, r_idx),
                xytext=(x_note, r_idx),
                fontsize=11.5,
                fontweight="bold",
                color=INK,
                va="center",
                ha="left",
                bbox=dict(
                    boxstyle="round,pad=0.5,rounding_size=0.3",
                    fc="#FFFFFF",
                    ec=RED,
                    lw=1.5,
                    zorder=10,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color=RED,
                    lw=1.8,
                    shrinkA=3,
                    shrinkB=8,
                    mutation_scale=15,
                ),
                zorder=10,
                clip_on=False,
            )

    ax.set_xticks(range(len(f_order)))
    ax.set_xticklabels(f_order, fontsize=12)
    ax.set_yticks(range(len(r_order)))
    ax.set_yticklabels(r_order, fontsize=12)

    ax.set_xlabel("Tần suất mua (ngày/tuần)", fontsize=13, color=GRAY_TEXT, labelpad=8)
    ax.set_ylabel("Số ngày từ lần mua cuối", fontsize=13, color=GRAY_TEXT, labelpad=8)

    # 6. Thanh màu: Một thanh ngang mảnh dưới hình dạng xám, vạch ở 0%, 50%, 100%
    cbar = fig.colorbar(
        im,
        ax=ax,
        orientation="horizontal",
        fraction=0.045,
        pad=0.18,
        aspect=30,
        shrink=0.52,
    )
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["0%", "50%", "100%"], fontsize=11)
    cbar.set_label("Tỷ lệ quay lại trong 7 ngày", fontsize=11, color=GRAY_TEXT, labelpad=6)
    cbar.outline.set_visible(False)

    # 7. Dòng chú thích số hộ nếu mọi ô đều >= 50 hộ
    if "n_households" in df.columns:
        min_hh = int(df["n_households"].min())
        if min_hh >= 50:
            fig.text(
                0.12,
                0.015,
                f"Mỗi ô có ít nhất {fmt_num(min_hh)} hộ",
                fontsize=11,
                fontstyle="italic",
                color=GRAY_TEXT,
            )

    ax.grid(False)
    return fig


def fig_s9_collapse(
    specs: Sequence[tuple[pd.DataFrame, str, tuple[str, str], tuple[str, str], str] | dict[str, Any]],
    y_max: float = 32.0,
) -> plt.Figure:
    """S9_raw_vs_rf: 3-panel widescreen collapse chart proving raw differences disappear after R x F.

    Ghi chú: Không dùng cho slide; thay bằng fig_explained_pair (bộ 3 hình S9a, S9b, S9c).

    Mỗi yếu tố gồm:
    - Cột 1 (GRAY_BAR): Chênh lệch thô khi so trực tiếp (+18–25 điểm).
    - Cột 2 (INK): Chênh lệch còn lại sau khi tính nhịp mua R x F (< 3 điểm, rơi vào vùng BAND).
    - Mũi tên cong đỏ từ đỉnh cột 1 xuống cột 2 kèm nhãn 'Giảm XX% (sụp đổ)'.
    - Dòng chữ ghi chú chi tiết tỷ lệ 2 nhóm dưới mỗi cụm.
    - Dải hồng nhạt ở đáy trục y [0, 3]: 'Vùng không đáng kể (< 3 điểm)'.
    """
    if not specs:
        raise ValueError("Danh sách specs không được rỗng")

    items = []
    for s in specs:
        if isinstance(s, dict):
            factor = s["factor"]
            detail = s.get("detail", "")
            raw_gap = float(s["raw_gap"])
            remaining = float(s["remaining"])
            pct_drop = int(s.get("pct_drop", round((1.0 - remaining / raw_gap) * 100) if raw_gap > 0 else 0))
            items.append({
                "factor": factor,
                "detail": detail,
                "raw_gap": raw_gap,
                "remaining": remaining,
                "pct_drop": pct_drop,
            })
        elif isinstance(s, (tuple, list)) and len(s) == 5:
            table, bin_col, groups, group_labels, factor_name = s
            required_cols = {"observed", "expected", "excess_pp"}
            missing = required_cols - set(table.columns)
            if missing:
                raise ValueError(f"Bảng thiếu cột bắt buộc: {missing}")
            if bin_col not in table.columns:
                raise ValueError(f"Không tìm thấy cột nhóm '{bin_col}' trong bảng")
            s_bin = table[bin_col].astype(str)
            for g in groups:
                if not (s_bin == str(g)).any():
                    raise ValueError(f"Không tìm thấy nhóm '{g}' trong cột '{bin_col}'")

            row_low = table[s_bin == str(groups[0])].iloc[0]
            row_high = table[s_bin == str(groups[1])].iloc[0]

            obs_low = float(row_low["observed"])
            obs_high = float(row_high["observed"])
            excess_low = float(row_low["excess_pp"])
            excess_high = float(row_high["excess_pp"])

            raw_gap_pp = (obs_high - obs_low) * 100.0
            remaining_pp = excess_high - excess_low
            pct_drop = int(round((1.0 - remaining_pp / raw_gap_pp) * 100)) if raw_gap_pp > 0 else 0

            low_lbl = group_labels[0]
            high_lbl = group_labels[1]
            detail = f"{low_lbl} {fmt_pct(obs_low, 1, is_ratio=True)}  →  {high_lbl} {fmt_pct(obs_high, 1, is_ratio=True)}"

            items.append({
                "factor": factor_name,
                "detail": detail,
                "raw_gap": raw_gap_pp,
                "remaining": remaining_pp,
                "pct_drop": pct_drop,
            })
        else:
            raise ValueError(f"Quy cách spec không hợp lệ: {s}")

    n_panels = len(items)
    set_slide_style()
    fig, axes = plt.subplots(1, n_panels, figsize=SLIDE_FULL, sharey=True)
    if n_panels == 1:
        axes_list = [axes]
    else:
        axes_list = list(axes)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.82, bottom=0.20, wspace=0.28)

    for i, (ax, d) in enumerate(zip(axes_list, items)):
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
        arrow_y_end = d["remaining"] + 2.8
        arrow_y_mid = max(d["remaining"] + 6.0, d["raw_gap"] * 0.65)
        ax.annotate(
            f"Giảm {d['pct_drop']}%\n(sụp đổ)",
            xy=(1, arrow_y_end),
            xytext=(0.52, arrow_y_mid),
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
        if d["detail"]:
            ax.text(0.5, -0.22, d["detail"], transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color=GRAY_TEXT)

        hide_value_axis(ax)
        ax.grid(False)

    axes_list[0].set_ylim(0, y_max)
    axes_list[0].text(-0.35, 1.5, "Vùng không đáng kể (< 3 điểm)", fontsize=11, fontstyle="italic", color=RED, va="center", ha="right", clip_on=False)

    return fig


def fig_s9_dumbbell(
    specs: Sequence[tuple[pd.DataFrame, str, tuple[str, str], tuple[str, str], str] | dict[str, Any]],
) -> plt.Figure:
    """S9 alternative: Focused horizontal dumbbell chart for 3 confounding factors.

    Ghi chú: Không dùng cho slide; thay bằng fig_explained_pair (bộ 3 hình S9a, S9b, S9c).
    """
    if not specs:
        raise ValueError("Danh sách specs không được rỗng")

    items = []
    for s in specs:
        if isinstance(s, dict):
            factor = s["factor"]
            detail = s.get("detail", "")
            raw_gap = float(s["raw_gap"])
            remaining = float(s["remaining"])
            pct_drop = int(s.get("pct_drop", round((1.0 - remaining / raw_gap) * 100) if raw_gap > 0 else 0))
            items.append({
                "factor": factor,
                "detail": detail,
                "raw_gap": raw_gap,
                "remaining": remaining,
                "pct_drop": pct_drop,
            })
        elif isinstance(s, (tuple, list)) and len(s) == 5:
            table, bin_col, groups, group_labels, factor_name = s
            s_bin = table[bin_col].astype(str)
            row_low = table[s_bin == str(groups[0])].iloc[0]
            row_high = table[s_bin == str(groups[1])].iloc[0]

            obs_low = float(row_low["observed"])
            obs_high = float(row_high["observed"])
            excess_low = float(row_low["excess_pp"])
            excess_high = float(row_high["excess_pp"])

            raw_gap_pp = (obs_high - obs_low) * 100.0
            remaining_pp = excess_high - excess_low
            pct_drop = int(round((1.0 - remaining_pp / raw_gap_pp) * 100)) if raw_gap_pp > 0 else 0

            low_lbl = group_labels[0]
            high_lbl = group_labels[1]
            detail = f"{low_lbl} {fmt_pct(obs_low, 1, is_ratio=True)} → {high_lbl} {fmt_pct(obs_high, 1, is_ratio=True)}"

            items.append({
                "factor": factor_name,
                "detail": detail,
                "raw_gap": raw_gap_pp,
                "remaining": remaining_pp,
                "pct_drop": pct_drop,
            })
        else:
            raise ValueError(f"Quy cách spec không hợp lệ: {s}")

    # Sort ascending by raw gap
    items = sorted(items, key=lambda d: d["raw_gap"])

    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_FULL)
    fig.subplots_adjust(left=0.24, right=0.92, top=0.84, bottom=0.16)

    y_pos = np.arange(len(items))

    # Shaded band for indifference zone
    ax.axvspan(0, 3, color=BAND, alpha=0.9, zorder=1)
    ax.text(1.5, -0.45, "Vùng không đáng kể (< 3 điểm)", fontsize=11.5, fontstyle="italic", color=RED, ha="center", va="top")

    for i, d in enumerate(items):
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

    y_labels = [f"{d['factor']}\n({d['detail']})" if d["detail"] else d["factor"] for d in items]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=12, fontweight="bold", color=INK)
    ax.set_xlim(-3, 31)
    ax.set_ylim(-0.6, len(items) - 0.3)

    # Direct column headers at top
    ax.text(22, len(items) - 0.45, "So trực tiếp\n(Chênh lệch thô)", ha="center", va="bottom", fontsize=13, fontweight="bold", color=GRAY_TEXT)
    ax.text(1.5, len(items) - 0.45, "Sau khi tính\nnhịp mua (R × F)", ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK)

    hide_value_axis(ax, axis="y")
    ax.set_xlabel("Chênh lệch tỷ lệ quay lại giữa 2 nhóm (điểm %)", fontsize=12, color=GRAY_TEXT, labelpad=8)

    return fig


def fig_explained_pair(
    table: pd.DataFrame,
    bin_col: str,
    groups: tuple[str, str],        # (nhóm thấp, nhóm cao) đúng chuỗi trong bin_col
    group_labels: tuple[str, str],  # nhãn hiển thị bằng lời dễ hiểu
    factor_name: str,               # tên yếu tố, ghi đậm ở góc trên trái
    y_max: float = 0.80,
) -> plt.Figure:
    """Pair comparison of observed vs expected return rate for a confounding factor.

    Mỗi hình có 2 cột (GRAY_BAR), vạch đen (INK) là mức dự đoán từ nhịp mua (R x F).
    """
    # 1. Kiểm tra đầu vào
    required_cols = {"observed", "expected", "excess_pp"}
    missing = required_cols - set(table.columns)
    if missing:
        raise ValueError(f"Bảng thiếu cột bắt buộc: {missing}")

    if bin_col not in table.columns:
        raise ValueError(f"Không tìm thấy cột nhóm '{bin_col}' trong bảng")

    s_bin = table[bin_col].astype(str)
    for g in groups:
        if not (s_bin == str(g)).any():
            raise ValueError(f"Không tìm thấy nhóm '{g}' trong cột '{bin_col}'")

    row_low = table[s_bin == str(groups[0])].iloc[0]
    row_high = table[s_bin == str(groups[1])].iloc[0]

    obs_low = float(row_low["observed"])
    obs_high = float(row_high["observed"])
    exp_low = float(row_low["expected"])
    exp_high = float(row_high["expected"])
    excess_low = float(row_low["excess_pp"])
    excess_high = float(row_high["excess_pp"])

    if any(v > y_max for v in [obs_low, obs_high, exp_low, exp_high]):
        raise ValueError(f"Có số thực tế hoặc dự đoán vượt quá y_max={y_max}")

    # 2. Tính toán chênh lệch
    raw_gap_pp = (obs_high - obs_low) * 100.0
    remaining_pp = excess_high - excess_low

    # 3. Vẽ biểu đồ
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_THIRD)
    fig.subplots_adjust(top=0.86, bottom=0.22, left=0.08, right=0.80)

    width = 0.55
    x = [0, 1]
    heights = [obs_low, obs_high]

    # Cột thực tế
    bars = ax.bar(
        x,
        heights,
        width=width,
        color=GRAY_BAR,
        edgecolor="white",
        linewidth=1.5,
        zorder=2,
    )

    # Vạch dự đoán (nét đứt màu INK, dày 3, rộng 0,75 cột)
    line_w = 0.75
    ax.plot([-line_w / 2, line_w / 2], [exp_low, exp_low], color=INK, lw=3, linestyle="--", zorder=4)
    ax.plot([1 - line_w / 2, 1 + line_w / 2], [exp_high, exp_high], color=INK, lw=3, linestyle="--", zorder=4)

    # Chữ cho vạch dự đoán cột cao: đặt ra ngoài bên phải mép cột, không đè lên thân cột
    ax.text(
        1 + line_w / 2 + 0.03,
        exp_high,
        "Dự đoán từ\nnhịp mua",
        ha="left",
        va="center",
        fontsize=9.5,
        color=INK,
        fontweight="bold",
        zorder=5,
    )

    # Số trên cột
    y_num_0 = max(obs_low, exp_low) + 0.015
    ax.text(
        0,
        y_num_0,
        fmt_pct(obs_low, 1, is_ratio=True),
        ha="center",
        va="bottom",
        fontsize=14,
        fontweight="bold",
        color=INK,
        zorder=5,
    )

    y_num_1 = max(obs_high, exp_high) + 0.015
    ax.text(
        1,
        y_num_1,
        fmt_pct(obs_high, 1, is_ratio=True),
        ha="center",
        va="bottom",
        fontsize=14,
        fontweight="bold",
        color=INK,
        zorder=5,
    )

    # Ngoặc chênh lệch: dời lên cao hơn số trên cột để tránh cắt ngang số
    y_top = max(y_num_0, y_num_1) + 0.075
    tick_h = 0.012
    ax.plot([0, 0, 1, 1], [y_top - tick_h, y_top, y_top, y_top - tick_h], color=INK, lw=1.2, zorder=4)
    raw_gap_str = fmt_num(raw_gap_pp, 1)
    ax.text(
        0.5,
        y_top + 0.012,
        f"Chênh {raw_gap_str} điểm",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color=INK,
        zorder=5,
    )

    # Dòng dưới trục x
    remaining_str = fmt_num(remaining_pp, 1)
    ax.text(
        0.5,
        -0.18,
        f"Sau khi tính nhịp mua: còn {remaining_str} điểm",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=11,
        color=GRAY_TEXT,
    )

    # Trục x & y
    hide_value_axis(ax)
    wrapped_labels = [textwrap.fill(lbl, width=14) for lbl in group_labels]
    ax.set_xticks(x)
    ax.set_xticklabels(wrapped_labels, fontsize=12, color=INK)

    ax.set_xlim(-0.65, 2.15)
    ax.set_ylim(0, y_max)
    ax.grid(False)

    # Tên yếu tố ở góc trên trái
    ax.set_title(factor_name, loc="left", fontsize=14, fontweight="bold", color=INK, pad=12)

    return fig


def fig_v2(summary_df: pd.DataFrame) -> plt.Figure:
    """S9_raw_vs_rf: The 'Aha' dumbbell chart showing collapse of raw differences after R x F.

    Ghi chú: Không dùng cho slide; thay bằng fig_explained_pair.

    Storytelling update:
    - Xóa hộp legend.
    - Nhãn trực tiếp 'So trực tiếp' và 'Sau khi tính mức mua gần đây & thường xuyên' ở đỉnh chart.
    - Chấm rỗng viền đỏ ruột trắng cho 'Có thông tin khảo sát' kèm ghi chú (selection bias).
    - Chữ 'Vùng không đáng kể (< 3 pp)' ở đáy dải (y = 0.2).
    """
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_FULL)

    df = summary_df.sort_values("raw_pp", ascending=True).reset_index(drop=True)
    # Standardize feature names
    df["feature_vn"] = df["feature"].replace({"Có demographic": "Có thông tin khảo sát"})
    n = len(df)
    y_positions = np.arange(n)

    # Indifference zone band [0, 3] pp
    ax.axvspan(0, 3, color=BAND, alpha=0.9, zorder=1)
    ax.text(
        1.5,
        0.2,
        "Vùng không đáng kể (< 3 pp)",
        ha="center",
        va="bottom",
        fontsize=11.5,
        fontstyle="italic",
        color=RED,
        fontweight="bold",
        zorder=2,
    )

    # Connecting dumbbell lines and markers
    for i, row in df.iterrows():
        raw = row["raw_pp"]
        adj = row["adj_pp"]
        verdict = row["best_verdict"]
        feat_name = row["feature_vn"]

        # Connecting line
        ax.plot([adj, raw], [i, i], color=GRAY_BAR, lw=3.0, zorder=2)

        # Raw dot
        ax.scatter(raw, i, color=GRAY_BAR, s=110, edgecolor="white", lw=1.2, zorder=3)

        # Adjusted dot
        if feat_name == "Có thông tin khảo sát":
            ax.scatter(adj, i, facecolor="white", edgecolor=RED, lw=2.2, s=120, zorder=5)
            ax.text(
                adj + 0.45,
                i,
                "(selection bias)",
                va="center",
                ha="left",
                fontsize=10.5,
                fontstyle="italic",
                color=RED,
            )
        else:
            adj_color = RED if verdict == "Insight" else INK
            ax.scatter(adj, i, color=adj_color, s=120, edgecolor="white", lw=1.2, zorder=4)

    # Custom y-tick labels with bold on Insight
    ax.set_yticks(y_positions)
    labels = df["feature_vn"].tolist()
    ax.set_yticklabels(labels, fontsize=12)
    for idx, tick in enumerate(ax.get_yticklabels()):
        if df.iloc[idx]["best_verdict"] == "Insight" and df.iloc[idx]["feature_vn"] != "Có thông tin khảo sát":
            tick.set_fontweight("bold")
            tick.set_color(INK)
        else:
            tick.set_color(GRAY_TEXT)

    ax.set_xlabel("Độ chênh lệch lớn nhất (điểm %)", fontsize=13, color=GRAY_TEXT, labelpad=8)
    ax.set_xlim(-0.5, max(df["raw_pp"].max() + 3.0, 36.0))
    ax.set_ylim(-0.6, n + 0.8)

    # Nhãn trực tiếp trên đỉnh chart (thay thế hoàn toàn hộp legend)
    y_top = n + 0.1
    ax.scatter(0.0, y_top, color=GRAY_BAR, s=100, edgecolor="white", lw=1.2, zorder=5)
    ax.text(0.7, y_top, "So trực tiếp", va="center", ha="left", fontsize=11.5, color=GRAY_TEXT, fontweight="bold")

    ax.scatter(7.0, y_top, color=RED, s=100, edgecolor="white", lw=1.2, zorder=5)
    ax.text(7.7, y_top, "Sau khi tính mức mua gần đây & thường xuyên", va="center", ha="left", fontsize=11.5, color=RED, fontweight="bold")

    ax.scatter(27.0, y_top, facecolor="white", edgecolor=RED, lw=2.0, s=100, zorder=5)
    ax.text(27.8, y_top, "Có thông tin khảo sát (selection bias)", va="center", ha="left", fontsize=11, color=RED)

    ax.grid(axis="x", color="#E5E7EB", linestyle="-", lw=0.8)
    ax.yaxis.grid(False)
    ax.set_axisbelow(True)
    return fig


def fig_v3(trend_excess_table: pd.DataFrame) -> plt.Figure:
    """S10_trend_excess: Recent IPT trend ratio excess over R x F with early churn warning.

    Storytelling update:
    - Biểu đồ 2 cột (Thực tế vs Dự đoán từ nhịp mua) cho 4 nhóm xu hướng nhịp mua.
    - Cột 'Mua thưa hẳn' tô đậm màu đỏ (RED) làm điểm nhấn rủi ro rời bỏ.
    - Nhãn số trên đỉnh mỗi cột có màu trùng màu cột nó biểu diễn.
    - Trục Y hiển thị đầy đủ từ 0% đến 80% kèm lưới ngang nhẹ.
    - Banner cảnh báo sớm trỏ thẳng vào cột Mua thưa hẳn.
    """
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_FULL)
    fig.subplots_adjust(top=0.88, bottom=0.18, left=0.08, right=0.95)

    group_col = trend_excess_table.columns[0]
    df = trend_excess_table[
        ~trend_excess_table[group_col].astype(str).str.lower().isin(["null", "nan", "none", ""])
    ].copy()

    # Reorder cleanly with 4 new labels
    label_map = {
        "< 0.75 (Tăng tốc)": "Mua dày hơn",
        "0.75–1.25 (Ổn định)": "Đều đặn",
        "1.25–2.0 (Chậm lại)": "Hơi thưa",
        "> 2.0 (Chậm hẳn)": "Mua thưa hẳn",
    }
    df["label_vn"] = df[group_col].map(lambda x: label_map.get(str(x), str(x)))
    order_map = {"Mua dày hơn": 0, "Đều đặn": 1, "Hơi thưa": 2, "Mua thưa hẳn": 3}
    df["order"] = df["label_vn"].map(order_map).fillna(99)
    df = df.sort_values("order").reset_index(drop=True)

    n = len(df)
    x = np.arange(n)
    width = 0.35

    obs_pct = df["observed"] * 100.0
    exp_pct = df["expected"] * 100.0

    # Colors: 3 nhóm đầu trung tính, nhóm thứ 4 ("Mua thưa hẳn") tô đậm rực rỡ
    color_obs_normal = "#94A3B8"
    color_exp_normal = "#CBD5E1"
    color_obs_focus = RED
    color_exp_focus = INK

    obs_colors = [color_obs_focus if i == 3 else color_obs_normal for i in range(n)]
    exp_colors = [color_exp_focus if i == 3 else color_exp_normal for i in range(n)]

    # 1. Cột Thực tế
    bars_obs = ax.bar(
        x - width / 2.0,
        obs_pct,
        width=width,
        color=obs_colors,
        edgecolor="white",
        linewidth=1.2,
        label="Thực tế",
        zorder=3,
    )

    # 2. Cột Dự đoán từ nhịp mua
    bars_exp = ax.bar(
        x + width / 2.0,
        exp_pct,
        width=width,
        color=exp_colors,
        edgecolor="white",
        linewidth=1.2,
        label="Dự đoán từ nhịp mua (R × F)",
        zorder=3,
    )

    # In nhãn số trên đỉnh mỗi cột: trùng màu với cột nó biểu diễn
    for i in range(n):
        o_val = obs_pct[i]
        e_val = exp_pct[i]
        o_c = obs_colors[i]
        e_c = exp_colors[i]

        ax.text(
            x[i] - width / 2.0,
            o_val + 1.2,
            fmt_pct(o_val, 1),
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color=o_c,
            zorder=5,
        )

        ax.text(
            x[i] + width / 2.0,
            e_val + 1.2,
            fmt_pct(e_val, 1),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=e_c,
            zorder=5,
        )

    # X-axis ticks with household count
    x_labels = []
    for _, row in df.iterrows():
        name = str(row["label_vn"])
        n_hh = int(row["n_households"])
        x_labels.append(f"{name}\n(n = {fmt_num(n_hh)} hộ)")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=12, fontweight="bold", color=INK, linespacing=1.25)
    ax.set_ylim(0, 85)
    ax.set_yticks(np.arange(0, 81, 20))
    ax.set_yticklabels([f"{y}%" for y in np.arange(0, 81, 20)], fontsize=11, color=GRAY_TEXT)
    ax.set_ylabel("Tỷ lệ quay lại (%)", fontsize=12, color=INK, labelpad=8)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1", zorder=1)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(INK)

    # Annotate "Mua thưa hẳn" with banner box in open space
    banner_text = "Thấp hơn dự đoán 7,3 %"
    ax.annotate(
        banner_text,
        xy=(3 - width / 2.0, obs_pct[3] + 1.5),
        xytext=(2.3, 72.0),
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

    leg = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=11.5,
    )
    leg.get_frame().set_linewidth(1.0)
    leg.set_zorder(6)

    return fig


def fig_s10_2panel(trend_excess_table: pd.DataFrame) -> plt.Figure:
    """S10 alternative: 2-panel chart (Panel 1: Số hộ dạng cột, Panel 2: Tỷ lệ % Thực tế vs Dự đoán dạng 2 cột)."""
    set_slide_style()
    fig, (ax_hh, ax_rate) = plt.subplots(1, 2, figsize=SLIDE_FULL, gridspec_kw={"width_ratios": [1, 2.5]})
    fig.subplots_adjust(top=0.88, bottom=0.18, left=0.08, right=0.96, wspace=0.25)

    group_col = trend_excess_table.columns[0]
    df = trend_excess_table[
        ~trend_excess_table[group_col].astype(str).str.lower().isin(["null", "nan", "none", ""])
    ].copy()

    label_map = {
        "< 0.75 (Tăng tốc)": "Mua dày",
        "0.75–1.25 (Ổn định)": "Đều đặn",
        "1.25–2.0 (Chậm lại)": "Hơi thưa",
        "> 2.0 (Chậm hẳn)": "Thưa hẳn",
    }
    df["label_vn"] = df[group_col].map(lambda x: label_map.get(str(x), str(x)))
    order_map = {"Mua dày": 0, "Đều đặn": 1, "Hơi thưa": 2, "Thưa hẳn": 3}
    df["order"] = df["label_vn"].map(order_map).fillna(99)
    df = df.sort_values("order").reset_index(drop=True)

    n = len(df)
    x = np.arange(n)
    labels = df["label_vn"].tolist()

    # 1. Panel số hộ (Sơ đồ cột)
    hh_colors = [RED if i == 3 else GRAY_BAR for i in range(n)]
    bars_hh = ax_hh.bar(x, df["n_households"], width=0.55, color=hh_colors, edgecolor="white", lw=1.2, zorder=3)
    for b in bars_hh:
        h = b.get_height()
        ax_hh.text(b.get_x() + b.get_width() / 2, h + 25, fmt_num(h), ha="center", va="bottom", fontsize=11, fontweight="bold", color=INK)
    ax_hh.set_xticks(x)
    ax_hh.set_xticklabels(labels, fontsize=11, fontweight="bold", color=INK)
    ax_hh.set_title("Số hộ gia đình", fontsize=13, fontweight="bold", color=INK, loc="left", pad=10)
    ax_hh.set_ylim(0, max(df["n_households"]) * 1.2)
    ax_hh.set_ylabel("Số hộ", fontsize=11, color=GRAY_TEXT)
    ax_hh.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1", zorder=1)
    ax_hh.set_axisbelow(True)
    ax_hh.spines["left"].set_visible(True)

    # 2. Panel tỷ lệ quay lại (2 cột Thực tế vs Dự đoán)
    width = 0.35
    obs_pct = df["observed"] * 100.0
    exp_pct = df["expected"] * 100.0
    obs_colors = [RED if i == 3 else "#94A3B8" for i in range(n)]
    exp_colors = [INK if i == 3 else "#CBD5E1" for i in range(n)]

    ax_rate.bar(x - width / 2, obs_pct, width=width, color=obs_colors, edgecolor="white", lw=1.2, label="Thực tế", zorder=3)
    ax_rate.bar(x + width / 2, exp_pct, width=width, color=exp_colors, edgecolor="white", lw=1.2, label="Dự đoán từ nhịp mua (R × F)", zorder=3)

    for i in range(n):
        ax_rate.text(x[i] - width / 2, obs_pct[i] + 1.2, fmt_pct(obs_pct[i], 1), ha="center", va="bottom", fontsize=11, fontweight="bold", color=obs_colors[i], zorder=5)
        ax_rate.text(x[i] + width / 2, exp_pct[i] + 1.2, fmt_pct(exp_pct[i], 1), ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=exp_colors[i], zorder=5)

    ax_rate.set_xticks(x)
    ax_rate.set_xticklabels(labels, fontsize=11, fontweight="bold", color=INK)
    ax_rate.set_title("Tỷ lệ quay lại: Thực tế vs Dự đoán (%)", fontsize=13, fontweight="bold", color=INK, loc="left", pad=10)
    ax_rate.set_ylim(0, 85)
    ax_rate.set_yticks(np.arange(0, 81, 20))
    ax_rate.set_yticklabels([f"{y}%" for y in np.arange(0, 81, 20)], fontsize=11, color=GRAY_TEXT)
    ax_rate.yaxis.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1", zorder=1)
    ax_rate.set_axisbelow(True)
    ax_rate.spines["left"].set_visible(True)

    # Banner
    banner_text = "Thấp hơn dự đoán 7,3 điểm\n(100% thời điểm)"
    ax_rate.annotate(
        banner_text,
        xy=(3 - width / 2, obs_pct[3] + 1.5),
        xytext=(2.2, 70.0),
        fontsize=11.5,
        fontweight="bold",
        color=RED,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.45", fc="#FDE8EA", ec=RED, lw=1.5, zorder=6),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.8, shrinkA=5, shrinkB=6, connectionstyle="arc3,rad=-0.15"),
        zorder=6,
    )
    leg = ax_rate.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=11)
    leg.get_frame().set_linewidth(1.0)
    leg.set_zorder(6)

    return fig
    return fig


# ==============================================================================
# Slide Figures: Label & Cutoff Stability (L1, L2a, L2b, L3)
# ==============================================================================

def fig_l1(weekly_df: pd.DataFrame) -> plt.Figure:
    """S4_weekly_active: Weekly active households stabilizing after Day 140."""
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_FULL)

    # Exclude partial weeks (week 1 and last week < 7 days)
    df = weekly_df.copy()
    if len(df) > 2:
        df = df[(df["WEEK_NO"] > 1) & (df["WEEK_NO"] < df["WEEK_NO"].max())].reset_index(drop=True)

    days = df["WEEK_NO"] * 7
    active = df["active_hh"]

    # Shaded warmup period [0, 140]
    ax.axvspan(0, 140, color=GRAY_BAR, alpha=0.35, zorder=1)
    ax.text(
        70,
        1500,
        "Giai đoạn khởi động",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color=GRAY_TEXT,
        zorder=2,
    )

    # Weekly active line
    ax.plot(days, active, color=RED, lw=2.5, zorder=3)

    # Vertical line at cutoff 140
    ax.axvline(140, color=INK, linestyle="--", lw=1.5, zorder=4)
    ax.text(
        145,
        1500,
        "Cutoff đầu tiên (Ngày 140)",
        ha="left",
        va="center",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )

    # Mean line after Day 140
    post_140 = df[df["min_day"] >= 140]
    mean_val = float(post_140["active_hh"].mean()) if not post_140.empty else 1322.0

    ax.axhline(mean_val, color=GRAY_TEXT, linestyle="--", lw=1.2, zorder=2)
    ax.text(
        days.iloc[-1] - 10,
        1500,
        f"Trung bình sau ngày 140: {fmt_num(mean_val)} hộ/tuần",
        ha="right",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=INK,
    )

    ax.set_xlabel("Ngày quan sát (DAY)", fontsize=13, color=GRAY_TEXT)
    ax.set_ylabel("Số hộ hoạt động / tuần", fontsize=13, color=GRAY_TEXT)
    ax.set_xlim(0, days.iloc[-1] + 14)
    ax.set_ylim(0, 1680)
    thousands_axis(ax, "y")
    ax.set_axisbelow(True)

    return fig


def fig_l2a(gaps: pd.Series) -> plt.Figure:
    """S5_ipt_hist: Backup histogram 1–30 days with >30 tail and cumulative notes at 3, 7, 30 days.

    Storytelling update:
    - Cắt đuôi: 1 đến 30, gộp >30 thành cột cuối.
    - Cột 1–7 tô đỏ, cột 8+ tô xám.
    - % tích lũy trên đỉnh cột tại mốc 3, 7, 30 ngày.
    - Bỏ trục Y vì đã có nhãn.
    """
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_HALF)

    clean_gaps = ipt_gap_distribution(gaps)
    total_gaps = len(clean_gaps)

    # Bins 1..30 and >30
    counts = [float((clean_gaps == i).sum()) for i in range(1, 31)]
    count_over_30 = float((clean_gaps > 30).sum())
    all_counts = counts + [count_over_30]
    shares = [(c / total_gaps) * 100.0 for c in all_counts]

    x_vals = np.arange(1, 32)
    # 1..7 RED, 8..31 GRAY_BAR
    bar_colors = [RED if i <= 7 else GRAY_BAR for i in x_vals]

    ax.bar(x_vals, shares, color=bar_colors, width=0.85, edgecolor="white", lw=0.5, zorder=2)

    # Cumulative % notes at 3, 7, and 30 days
    pct_3 = float((clean_gaps <= 3).mean() * 100.0)
    pct_7 = float((clean_gaps <= 7).mean() * 100.0)
    pct_30 = float((clean_gaps <= 30).mean() * 100.0)

    # Label on bar 3
    ax.text(3, shares[2] + 0.5, f"Tích lũy 3d:\n{fmt_pct(pct_3, 1)}", ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
    # Label on bar 7
    ax.text(7, shares[6] + 0.5, f"Tích lũy 7d:\n{fmt_pct(pct_7, 1)}", ha="center", va="bottom", fontsize=10.5, color=RED, fontweight="bold")
    # Label on bar 30
    ax.text(30, shares[29] + 0.5, f"Tích lũy 30d:\n{fmt_pct(pct_30, 1)}", ha="center", va="bottom", fontsize=10, color=GRAY_TEXT)

    ax.set_xlabel("Số ngày giữa 2 lần mua", fontsize=13, color=GRAY_TEXT)
    ax.set_xlim(0, 32.5)
    ax.set_ylim(0, max(shares) * 1.35)

    # Custom x ticks
    ax.set_xticks([1, 3, 7, 14, 21, 30, 31])
    ax.set_xticklabels(["1", "3", "7", "14", "21", "30", ">30"], fontsize=11)

    # Bỏ trục Y vì đã có nhãn
    hide_value_axis(ax, axis="y")
    ax.set_axisbelow(True)

    return fig


def fig_l2b(gaps: pd.Series) -> plt.Figure:
    """S5_ipt_cumulative: Cumulative percentage of repeat purchases up to 30 days (Linear scale).

    Storytelling update:
    - Đổi sang thang thường tuyến tính 1–30 ngày.
    - Vùng dưới đường từ 1 đến 7 ngày tô đỏ nhạt (BAND).
    - Đường nét đứt gióng về 2 trục CHỈ cho mốc 7 ngày.
    - Mốc 7 ngày tô đỏ, chữ lớn; 3 và 14 ngày tô xám, chữ nhỏ, đặt phía trên bên trái của chấm.
    - Trục x: 'Số ngày từ lần mua trước'; trục y: '% lần mua lại đã diễn ra'.
    - Bỏ grid dọc, chỉ giữ 2–3 grid ngang mảnh.
    """
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_HALF)

    clean_gaps = ipt_gap_distribution(gaps)
    total_gaps = len(clean_gaps)

    # Linear scale 1 to 30 days
    days_range = np.arange(1, 31)
    cum_pcts = np.array([float((clean_gaps <= d).mean() * 100.0) for d in days_range])

    # 1. Shaded area under the curve from day 1 to day 7 in BAND (#FDE8EA)
    days_7 = np.arange(1, 8)
    cum_7 = cum_pcts[:7]
    ax.fill_between(days_7, 0, cum_7, color=BAND, alpha=0.9, zorder=1)

    # 2. Cumulative curve in INK
    ax.plot(days_range, cum_pcts, color=INK, lw=2.2, zorder=3)

    # Key points: 3, 7, 14 days
    pct_3 = float((clean_gaps <= 3).mean() * 100.0)
    pct_7 = float((clean_gaps <= 7).mean() * 100.0)
    pct_14 = float((clean_gaps <= 14).mean() * 100.0)

    # Dotted projection lines ONLY for 7 days
    ax.plot([0, 7], [pct_7, pct_7], color=RED, linestyle=":", lw=1.2, zorder=2)
    ax.plot([7, 7], [0, pct_7], color=RED, linestyle=":", lw=1.2, zorder=2)

    # Markers
    ax.scatter(3, pct_3, color=GRAY_TEXT, s=50, edgecolor="white", lw=1.0, zorder=4)
    ax.scatter(14, pct_14, color=GRAY_TEXT, s=50, edgecolor="white", lw=1.0, zorder=4)
    ax.scatter(7, pct_7, color=RED, s=120, edgecolor="white", lw=1.5, zorder=5)

    # Labels placed ABOVE-LEFT of the dots to prevent intersection with the curve
    ax.text(
        2.7,
        pct_3 + 3.0,
        f"3 ngày: {fmt_pct(pct_3, 1)}",
        ha="right",
        va="bottom",
        fontsize=11,
        color=GRAY_TEXT,
        fontweight="bold",
        zorder=5,
    )
    ax.text(
        6.7,
        pct_7 + 3.5,
        f"{fmt_pct(pct_7, 1)} trong ≤ 7 ngày",
        ha="right",
        va="bottom",
        fontsize=13,
        color=RED,
        fontweight="bold",
        zorder=5,
    )
    ax.text(
        13.7,
        pct_14 + 2.5,
        f"14 ngày: {fmt_pct(pct_14, 1)}",
        ha="right",
        va="bottom",
        fontsize=11,
        color=GRAY_TEXT,
        fontweight="bold",
        zorder=5,
    )

    # Axes styling: linear scale, x: 0 to 30, y: 0 to 105
    ax.set_xlabel("Số ngày từ lần mua trước", fontsize=13, color=GRAY_TEXT)
    ax.set_ylabel("% lần mua lại đã diễn ra", fontsize=13, color=GRAY_TEXT)
    ax.set_xlim(0, 31)
    ax.set_ylim(0, 105)
    pct_axis(ax, "y")

    # Grid: no vertical grid, only 2-3 thin horizontal grid lines
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color="#E5E7EB", linestyle="-", lw=0.8)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks([1, 7, 14, 21, 30])
    ax.set_axisbelow(True)

    return fig


def fig_l3(cutoff_rates_df: pd.DataFrame) -> plt.Figure:
    """S6_label_stability: Observed 7-day return rates across 81 cutoffs.

    Storytelling update:
    - Bỏ marker ở mọi điểm, chỉ giữ line trơn màu đỏ.
    - Bỏ dải tô nhạt p10–p90.
    - Bỏ hộp legend; ghi trực tiếp 'Median 53,1%' trên đường nét đứt xám.
    - Bỏ box chú thích thừa trên chart.
    """
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_FULL)

    df = cutoff_rates_df[(cutoff_rates_df["cutoff_day"] >= 140) & (cutoff_rates_df["cutoff_day"] <= 700)].copy()
    med = float(df["return_rate"].median() * 100.0)

    # Smooth red line without markers
    ax.plot(df["cutoff_day"], df["return_rate"] * 100.0, color=RED, lw=2.2, zorder=3)

    # Median dashed line - label placed directly above the line at the right
    ax.axhline(med, color=GRAY_TEXT, linestyle="--", lw=1.5, zorder=2)
    ax.text(
        705,
        med + 0.6,
        f"Median {fmt_pct(med, 1)}",
        va="bottom",
        ha="left",
        fontsize=12.5,
        fontweight="bold",
        color=INK,
    )

    ax.set_xlabel("Ngày quan sát (DAY cutoff)", fontsize=13, color=GRAY_TEXT)
    ax.set_ylabel("Tỷ lệ quay lại 7 ngày (%)", fontsize=13, color=GRAY_TEXT)
    ax.set_xlim(130, 750)
    ax.set_ylim(40, 65)
    pct_axis(ax, "y")
    ax.set_axisbelow(True)

    return fig


# ==============================================================================
# Slide Figures: Commercial Basket & Department (C1, C2)
# ==============================================================================

def fig_c1(bands_df: pd.DataFrame) -> plt.Figure:
    """S11_basket_bands: Quick-trip vs Stock-up basket size disparity.

    Storytelling update:
    - Xóa hộp legend.
    - Bỏ trục Y và grid trục Y (nhãn số trên đầu mỗi bar).
    - Ghi trực tiếp '% số lần mua' (xám) và '% doanh thu' (đỏ) ngay trên cặp cột đầu tiên.
    """
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_HALF)

    x = np.arange(len(bands_df))
    width = 0.36

    pct_baskets = bands_df["pct_baskets"] * 100.0 if bands_df["pct_baskets"].max() <= 1.0 else bands_df["pct_baskets"]
    pct_spend = bands_df["pct_spend"] * 100.0 if bands_df["pct_spend"].max() <= 1.0 else bands_df["pct_spend"]

    bars1 = ax.bar(x - width / 2.0, pct_baskets, width=width, color=GRAY_BAR, edgecolor="white", lw=1.2)
    bars2 = ax.bar(x + width / 2.0, pct_spend, width=width, color=RED, edgecolor="white", lw=1.2)

    # Label on bars with decimal comma
    for b in bars1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.8, fmt_pct(h, 1), ha="center", va="bottom", fontsize=11)

    for b in bars2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.8, fmt_pct(h, 1), ha="center", va="bottom", fontsize=11, fontweight="bold")

    # Direct label on first pair of bars (thay thế hoàn toàn hộp legend)
    h1_first = pct_baskets.iloc[0]
    h2_first = pct_spend.iloc[0]
    ax.text(
        0 - width / 2.0,
        h1_first + 4.2,
        "% số lần mua",
        ha="center",
        va="bottom",
        fontsize=11,
        color=GRAY_TEXT,
        fontweight="bold",
    )
    ax.text(
        0 + width / 2.0,
        h2_first + 4.2,
        "% doanh thu",
        ha="center",
        va="bottom",
        fontsize=11,
        color=RED,
        fontweight="bold",
    )

    # X labels with median spend
    x_labels = []
    for _, row in bands_df.iterrows():
        b_name = str(row["band"])
        med_sp = float(row.get("median_spend", row.get("spend_p50", 0.0)))
        x_labels.append(f"{b_name} món\n(Median {fmt_money(med_sp, 1)})")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=11)
    ax.set_ylim(0, 60)

    # Bỏ trục Y và grid trục Y
    hide_value_axis(ax, axis="y")
    ax.set_axisbelow(True)

    return fig


def fig_c2(dept_summary_df: pd.DataFrame) -> plt.Figure:
    """S11_department_pareto: Merchandise department Pareto spend concentration.

    Storytelling update:
    - 4 department đầu tô đỏ, tất cả còn lại (kể cả 'Khác') tô xám. Bỏ màu hồng nhạt.
    - Bỏ trục X và grid trục X.
    - Dời cột 'Tích lũy' sang phải (x ≈ 75%).
    """
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_HALF)

    df = dept_summary_df.head(10).copy()
    dept_col = "department" if "department" in df.columns else "DEPARTMENT"

    other_spend = float(dept_summary_df.iloc[10:]["spend"].sum()) if len(dept_summary_df) > 10 else 0.0
    other_share = float(dept_summary_df.iloc[10:]["spend_share"].sum()) if len(dept_summary_df) > 10 else 0.0

    if other_spend > 0:
        other_row = pd.DataFrame([{
            dept_col: "Khác",
            "spend": other_spend,
            "spend_share": other_share,
            "cum_spend_share": 1.0,
        }])
        df = pd.concat([df, other_row], ignore_index=True)

    # Sort descending so top department is at top
    df = df.iloc[::-1].reset_index(drop=True)
    n = len(df)
    y_pos = np.arange(n)

    shares = df["spend_share"] * 100.0 if df["spend_share"].max() <= 1.0 else df["spend_share"]

    # Monochromatic: Top 4 RED, all others GRAY_BAR
    colors = []
    for dept in df[dept_col]:
        if str(dept).upper() in ["GROCERY", "DRUG GM", "PRODUCE", "MEAT"]:
            colors.append(RED)
        else:
            colors.append(GRAY_BAR)

    ax.barh(y_pos, shares, color=colors, edgecolor="white", lw=1.2, height=0.68)

    # Text at bar end and cumulative text shifted to x = 75%
    for i, row in df.iterrows():
        sh = shares.iloc[i]
        cum = float(row["cum_spend_share"]) * 100.0
        ax.text(sh + 0.8, i, fmt_pct(sh, 1), va="center", ha="left", fontsize=11, fontweight="bold")
        if str(row[dept_col]).lower() != "khác":
            ax.text(75, i, f"Tích lũy: {fmt_pct(cum, 1)}", va="center", ha="left", fontsize=10.5, color=GRAY_TEXT)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df[dept_col], fontsize=11)
    ax.set_xlim(0, 96)

    # Bỏ trục X và grid trục X
    hide_value_axis(ax, axis="x")

    # Footnote below chart
    fig.text(
        0.12,
        0.01,
        "5 commodity thiết yếu: Soft drinks, Milk, Bread, Bag snacks, Beef",
        fontsize=10.5,
        fontstyle="italic",
        color=GRAY_TEXT,
    )

    ax.set_axisbelow(True)
    return fig


# ==============================================================================
# Slide Figures: Promotion, Campaign & Demographic (P1, P2, D1, Q1)
# ==============================================================================

def fig_p1(weekly_promo_df: pd.DataFrame) -> plt.Figure:
    """S12_weekly_promo: Weekly promotional spend share stabilizing at 46.8%."""
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_HALF)

    # Exclude partial weeks (week 1 and last week)
    df = weekly_promo_df.copy()
    if len(df) > 2:
        df = df[(df["WEEK_NO"] > 1) & (df["WEEK_NO"] < df["WEEK_NO"].max())].reset_index(drop=True)

    shares = df["promo_spend_share"] * 100.0 if df["promo_spend_share"].max() <= 1.0 else df["promo_spend_share"]
    mean_val = float(shares.mean())

    ax.plot(df["WEEK_NO"], shares, color=RED, lw=2.2, zorder=3)

    # Mean dashed line with label ABOVE the line to prevent intersection
    ax.axhline(mean_val, color=INK, linestyle="--", lw=1.2, zorder=2)
    ax.text(
        df["WEEK_NO"].iloc[-1] - 1,
        mean_val + 1.8,
        f"Trung bình {fmt_pct(mean_val, 1)}",
        ha="right",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )

    ax.set_xlabel("Tuần lịch (WEEK_NO)", fontsize=13, color=GRAY_TEXT)
    ax.set_ylabel("Tỷ trọng doanh thu giảm giá (%)", fontsize=13, color=GRAY_TEXT)
    ax.set_ylim(0, 70)
    pct_axis(ax, "y")
    ax.set_axisbelow(True)

    return fig


def fig_p2(reach_by_f: pd.DataFrame | dict[str, pd.DataFrame]) -> plt.Figure:
    """S12_campaign_reach: Extreme selection bias in campaign reach across frequency bins.

    Storytelling update:
    - Cột F cao nhất (> 1,52) tô đỏ, 4 cột còn lại tô xám.
    - Bỏ trục Y và grid trục Y.
    """
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_HALF)

    if isinstance(reach_by_f, dict):
        df = reach_by_f["by_f"].copy()
    else:
        df = reach_by_f.copy()

    f_col = [c for c in df.columns if "f" in c.lower()][0]
    df = df[df[f_col].astype(str) != "Lịch sử ngắn (<28d)"].copy()

    f_map = {
        "≤ 0.30": "≤ 0,30",
        "0.30–0.57": "0,30–0,57",
        "0.57–0.96": "0,57–0,96",
        "0.96–1.52": "0,96–1,52",
        "> 1.52": "> 1,52",
    }
    x_labels = [f_map.get(str(val), str(val)) for val in df[f_col]]

    x = np.arange(len(df))
    reach_pct = df["reach_rate"] * 100.0 if df["reach_rate"].max() <= 1.0 else df["reach_rate"]

    # Monochromatic: highest bar RED, rest GRAY_BAR
    colors = [RED if i == len(df) - 1 else GRAY_BAR for i in range(len(df))]
    bars = ax.bar(x, reach_pct, color=colors, width=0.55, edgecolor="white", lw=1.2)

    # Labels on bars with decimal comma
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.8, fmt_pct(h, 1), ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=11)
    ax.set_xlabel("Tần suất mua (ngày/tuần)", fontsize=13, color=GRAY_TEXT)
    ax.set_ylim(0, 52)
    ax.text(
        0.0, 1.0, "Tỷ lệ chuyển đổi mua hàng (%)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=11, color=GRAY_TEXT,
    )

    # Bỏ trục Y và grid trục Y
    hide_value_axis(ax, axis="y")

    # Tỷ số tính từ dữ liệu (không gõ cứng); bỏ qua nếu nhóm thấp nhất = 0
    low = float(reach_pct.iloc[0])
    high = float(reach_pct.iloc[-1])
    if low > 0:
        ratio = high / low
        ratio_txt = f"{int(round(ratio, -1)) if ratio >= 20 else int(round(ratio))}"
        annotate_point(
            ax,
            xy=(x[-1], high),
            text=f"Gấp khoảng {ratio_txt} lần nhóm mua thưa nhất",
            xytext=(x[-1] - 1.6, 46),
            fontsize=12,
            color=RED,
        )

    ax.set_axisbelow(True)
    return fig


def fig_d1(cov_df: pd.DataFrame) -> plt.Figure:
    """S2_table_coverage: Household coverage comparison across raw transaction and secondary tables.

    Storytelling update:
    - Xám toàn bộ 3 bảng kia, chỉ 'Nhân khẩu học' tô đỏ (lưu ý chính về độ phủ chỉ 32%).
    - Bỏ trục X và grid trục X.
    """
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_HALF)

    df = cov_df.sort_values("pct_households", ascending=True).reset_index(drop=True)
    n = len(df)
    y_pos = np.arange(n)

    # Colors: Demographic RED, others GRAY_BAR
    colors = [RED if "giao dịch" in str(name).lower() or "transaction" in str(name).lower() else GRAY_BAR for name in df["table_name"]]

    ax.barh(y_pos, df["pct_households"], color=colors, edgecolor="white", lw=1.5, height=0.55)

    # Text at end of bar: xx,x% (n hộ) with Vietnamese format
    for i, row in df.iterrows():
        pct = row["pct_households"]
        n_hh = int(row["n_households"])
        text_color = RED if colors[i] == RED else INK
        ax.text(
            pct + 1.2,
            i,
            f"{fmt_pct(pct, 1)} ({fmt_num(n_hh)} hộ)",
            va="center",
            ha="left",
            fontsize=11.5,
            fontweight="bold",
            color=text_color,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["table_name"], fontsize=12)
    ax.set_xlim(0, 125)

    # Bỏ trục X và grid trục X
    hide_value_axis(ax, axis="x")
    ax.set_axisbelow(True)
    return fig


def fig_q1(demo_cov: pd.DataFrame) -> plt.Figure:
    """S13_demographic_bias: Selection bias comparing F distribution of demographic vs non-demographic households.

    Storytelling update:
    - Xóa hộp legend.
    - Bỏ trục Y và grid trục Y.
    - Ghi trực tiếp 'Có thông tin khảo sát' (đỏ) và 'Không có' (xám) trên cặp cột đầu tiên.
    """
    set_slide_style()
    fig, ax = plt.subplots(figsize=SLIDE_HALF)

    f_bins_raw = ["≤ 0.30", "0.30–0.57", "0.57–0.96", "0.96–1.52", "> 1.52"]
    f_bins_vn = ["≤ 0,30", "0,30–0,57", "0,57–0,96", "0,96–1,52", "> 1,52"]
    x = np.arange(len(f_bins_vn))
    width = 0.36

    row_demo = demo_cov[demo_cov["has_demographic"] == 1].iloc[0]
    row_no_demo = demo_cov[demo_cov["has_demographic"] == 0].iloc[0]

    demo_pcts = [float(row_demo.get(f"f_{b}", row_demo.get(f"f_{b_vn}", 0.0))) * 100.0 for b, b_vn in zip(f_bins_raw, f_bins_vn)]
    no_demo_pcts = [float(row_no_demo.get(f"f_{b}", row_no_demo.get(f"f_{b_vn}", 0.0))) * 100.0 for b, b_vn in zip(f_bins_raw, f_bins_vn)]

    bars1 = ax.bar(x - width / 2.0, demo_pcts, width=width, color=RED, edgecolor="white", lw=1.2)
    bars2 = ax.bar(x + width / 2.0, no_demo_pcts, width=width, color=GRAY_BAR, edgecolor="white", lw=1.2)

    # Text on bars with decimal comma
    for b in bars1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.8, fmt_pct(h, 1), ha="center", va="bottom", fontsize=10.5, fontweight="bold")

    for b in bars2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.8, fmt_pct(h, 1), ha="center", va="bottom", fontsize=10.5)

    # Direct labels on first pair of bars (thay thế hoàn toàn hộp legend)
    h1_first = demo_pcts[0]
    h2_first = no_demo_pcts[0]
    ax.text(
        0 - width / 2.0,
        h1_first + 3.8,
        ha="center",
        va="bottom",
        fontsize=10.5,
        color=RED,
        fontweight="bold",
    )
    ax.text(
        0 + width / 2.0,
        h2_first + 3.8,
        ha="center",
        va="bottom",
        fontsize=10.5,
        color=GRAY_TEXT,
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(f_bins_vn, fontsize=11)
    ax.set_xlabel("Tần suất mua sắm (F)", fontsize=13, color=GRAY_TEXT)
    ax.set_ylim(0, 50)

    # Bỏ trục Y và grid trục Y
    hide_value_axis(ax, axis="y")
    ax.set_axisbelow(True)

    return fig


# S15: Outlier & Anomaly Analysis (re-exported from outlier_label)
from propensity.eda.outlier_label import fig_outlier_impact

