"""Unit tests for outlier_label: flags, label impact, sensitivity, and S15 visualization.

Verifies:
- Requirement 1: Hình có đúng một trục, và độ dài mỗi cột bằng excess_pp.
- Requirement 2: Cột có |chênh| < 3 màu xám. Cột <= -3 kèm verdict Insight màu đỏ (RED).
  Cột >= +3 kèm verdict Insight màu navy (NAVY). Cột trong artifact_flags màu xám (GRAY_BAR) với viền nét đứt.
- Requirement 3: Nhãn có dạng "−11,6 điểm": dấu "−" (U+2212), dấu phẩy, không còn dấu chấm thập phân.
- Requirement 4: Cờ có n_rows = 0 bị bỏ khỏi hình mà không lỗi (kèm thông báo print).
- Requirement 5: excess_with_finer_f trên dữ liệu đồ chơi: khi F trong ô thô không đồng đều, phần chênh giảm khi chia mịn hơn.
- Requirement 6: flag_overlap trả đúng tỷ lệ trên dữ liệu đồ chơi.
- Additional tests: OutlierConfig, modified_z_score, outlier_flags, sensitivity_without.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import pytest

from propensity.eda.outlier_label import (
    FLAG_FRIENDLY_NAMES,
    OutlierConfig,
    excess_with_finer_f,
    fig_outlier_impact,
    flag_overlap,
    modified_z_score,
    outlier_flags,
    outlier_label_impact,
    sensitivity_without,
)
from propensity.viz.slide_style import GRAY_BAR, INK, NAVY, RED, fmt_pp


def test_fmt_pp_formatting() -> None:
    """Requirement 3: Nhãn có dạng '−11,6 điểm': dấu '−' (U+2212), dấu phẩy, không còn dấu chấm thập phân."""
    res_neg = fmt_pp(-11.588, 1)
    assert res_neg == "−11,6 điểm"
    assert "−" in res_neg  # U+2212
    assert "," in res_neg
    assert "." not in res_neg.split(" ")[0]

    res_pos = fmt_pp(5.219, 1)
    assert res_pos == "+5,2 điểm"
    assert "+" in res_pos
    assert "," in res_pos
    assert "." not in res_pos.split(" ")[0]

    res_zero = fmt_pp(0.0, 1)
    assert res_zero == "0,0 điểm"


def test_fig_outlier_impact_single_axis_and_bar_lengths() -> None:
    """Requirement 1: Hình có đúng một trục, và độ dài mỗi cột bằng excess_pp."""
    impact = pd.DataFrame({
        "flag": ["flag_1", "flag_2", "flag_3"],
        "n_rows": [1000, 2000, 1500],
        "n_households": [100, 200, 150],
        "row_share": [0.05, 0.10, 0.075],
        "observed": [0.40, 0.52, 0.60],
        "expected": [0.55, 0.52, 0.50],
        "excess_pp": [-15.0, 0.0, 10.0],
        "verdict": ["Insight", "Đã được R × F giải thích", "Insight"],
    })

    fig = fig_outlier_impact(impact)
    assert len(fig.axes) == 1
    ax = fig.axes[0]

    # Find bars
    bars = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_height() == 0.52]
    assert len(bars) == 3

    # Bars are sorted ascending by excess_pp: -15.0, 0.0, 10.0
    bar_widths = [b.get_width() for b in bars]
    assert bar_widths == pytest.approx([-15.0, 0.0, 10.0])

    plt.close(fig)


def test_fig_outlier_impact_color_rules_and_artifacts() -> None:
    """Requirement 2: Cột |chênh| < 3 màu xám, <= -3 Insight màu đỏ, >= +3 Insight màu navy, artifact màu xám viền nét đứt."""
    impact = pd.DataFrame({
        "flag": ["flag_neg", "flag_zero", "flag_pos", "flag_art"],
        "n_rows": [1000, 1000, 1000, 1000],
        "n_households": [100, 100, 100, 100],
        "row_share": [0.05, 0.05, 0.05, 0.05],
        "observed": [0.35, 0.51, 0.65, 0.65],
        "expected": [0.50, 0.50, 0.50, 0.50],
        "excess_pp": [-15.0, 1.0, 15.0, 15.0],
        "verdict": ["Insight", "Đã được R × F giải thích", "Insight", "Insight"],
    })

    # flag_art is marked as artifact
    fig = fig_outlier_impact(impact, artifact_flags=("flag_art",))
    ax = fig.axes[0]

    # Sorted order of excess_pp:
    # 0: flag_neg (-15.0, Insight) -> RED
    # 1: flag_zero (+1.0, <3) -> GRAY_BAR
    # 2: flag_art (+15.0, artifact) -> GRAY_BAR with linestyle '--'
    # 3: flag_pos (+15.0, Insight) -> NAVY
    bars = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_height() == 0.52]
    assert len(bars) == 4

    c0 = to_hex(bars[0].get_facecolor()).upper()
    c1 = to_hex(bars[1].get_facecolor()).upper()
    c2 = to_hex(bars[2].get_facecolor()).upper()
    c3 = to_hex(bars[3].get_facecolor()).upper()

    assert c0 == RED.upper(), "Cột <= -3 và verdict Insight phải màu RED"
    assert c1 == GRAY_BAR.upper(), "Cột trong vùng +-3 phải màu GRAY_BAR"
    assert c2 == GRAY_BAR.upper(), "Cột trong artifact_flags phải màu GRAY_BAR"
    assert bars[2].get_linestyle() == "--", "Cột trong artifact_flags phải có viền nét đứt"
    assert c3 == NAVY.upper(), "Cột >= +3 và verdict Insight phải màu NAVY"

    plt.close(fig)


def test_fig_outlier_impact_omits_empty_flags(capsys: pytest.CaptureFixture[str]) -> None:
    """Requirement 4: Cờ có n_rows = 0 bị bỏ khỏi hình mà không lỗi (kèm câu print)."""
    impact = pd.DataFrame({
        "flag": ["flag_active", "flag_empty"],
        "n_rows": [1000, 0],
        "n_households": [100, 0],
        "row_share": [1.0, 0.0],
        "observed": [0.60, 0.0],
        "expected": [0.50, 0.0],
        "excess_pp": [10.0, 0.0],
        "verdict": ["Insight", "Không đủ dữ liệu"],
    })

    fig = fig_outlier_impact(impact)
    ax = fig.axes[0]
    bars = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_height() == 0.52]
    assert len(bars) == 1

    captured = capsys.readouterr()
    assert "Bỏ các cờ không có dòng nào" in captured.out
    assert "flag_empty" in captured.out

    plt.close(fig)


def test_excess_with_finer_f_on_toy_data() -> None:
    """Requirement 5: excess_with_finer_f trên dữ liệu đồ chơi: khi F trong ô thô không đồng đều, phần chênh giảm khi chia mịn hơn."""
    # 20 observations in same recency bin '1–7'
    # 10 rows have F_c = 1.0 (target = 0, flag = 0)
    # 10 rows have F_c = 10.0 (target = 1, flag = 1)
    toy_panel = pd.DataFrame({
        "household_key": range(20),
        "cutoff_day": [140] * 20,
        "recency_bin": ["1–7"] * 20,
        "F_c": [1.0] * 10 + [10.0] * 10,
        "F_bin": ["> 1.52"] * 20,
        "target": [0] * 10 + [1] * 10,
        "flag_high_f": [0] * 10 + [1] * 10,
        "expected_rf": [0.50] * 20,
    })

    res = excess_with_finer_f(toy_panel, flag_col="flag_high_f", n_f_bins=2)
    # 5-bin coarse excess: target=1.0, expected=0.5 -> excess = +50 pp
    # 2-bin finer F: for F_c = 10.0, expected becomes 1.0 -> excess = 0.0 pp
    assert res["excess_5bins"] == pytest.approx(50.0)
    assert res["excess_10bins"] == pytest.approx(0.0)
    assert res["excess_10bins"] < res["excess_5bins"]


def test_flag_overlap_on_toy_data() -> None:
    """Requirement 6: flag_overlap trả đúng tỷ lệ trên dữ liệu đồ chơi."""
    toy = pd.DataFrame({
        "flag_test": [1, 1, 1, 1, 1, 0, 0],
        "ipt_trend_bin": [
            "> 2.0 (Chậm hẳn)",
            "> 2.0 (Chậm hẳn)",
            "> 2.0 (Chậm hẳn)",
            "> 2.0 (Chậm hẳn)",
            "0.75–1.25 (Ổn định)",
            "> 2.0 (Chậm hẳn)",
            "0.75–1.25 (Ổn định)",
        ],
    })

    # Among 5 rows with flag_test == 1, 4 have '> 2.0 (Chậm hẳn)' -> overlap = 4/5 = 0.8
    ovl = flag_overlap(toy, "flag_test", ref_col="ipt_trend_bin", ref_value="> 2.0 (Chậm hẳn)")
    assert ovl == pytest.approx(0.80)


def test_outlier_config_defaults() -> None:
    cfg = OutlierConfig()
    assert cfg.mad_z == 3.5
    assert cfg.basket_quantile == 0.999
    assert cfg.fuel_day_share == 0.5
    assert cfg.return_line_share == 0.05
    assert cfg.ratio_quantile == 0.99


def test_modified_z_score_mad_zero_no_error() -> None:
    s_const = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    z = modified_z_score(s_const)
    assert (z == 0.0).all()


def test_flag_fuel_mostly_three_out_of_four_days() -> None:
    raw_tx = pd.DataFrame({
        "household_key": [1, 1, 1, 1, 2, 2, 2, 2],
        "DAY": [10, 20, 30, 40, 10, 20, 30, 40],
        "PRODUCT_ID": [101, 101, 101, 102, 101, 101, 102, 102],
        "SALES_VALUE": [20.0, 25.0, 30.0, 15.0, 20.0, 25.0, 15.0, 18.0],
    })
    prod = pd.DataFrame({
        "PRODUCT_ID": [101, 102],
        "DEPARTMENT": ["KIOSK-GAS", "GROCERY"],
    })
    panel = pd.DataFrame({
        "household_key": [1, 2],
        "cutoff_day": [50, 50],
        "target": [1, 0],
        "expected_rf": [0.5, 0.5],
    })

    flags = outlier_flags(panel, raw_tx, prod, cutoffs=[50])
    assert "flag_fuel_mostly" in flags.columns
    res = flags.set_index("household_key")["flag_fuel_mostly"]
    assert res.loc[1] == 1
    assert res.loc[2] == 0


def test_sensitivity_without_empty_flag_all_diffs_zero() -> None:
    toy = pd.DataFrame({
        "household_key": [1, 2, 3, 4],
        "cutoff_day": [140, 140, 140, 140],
        "target": [1, 0, 1, 0],
        "expected_rf": [0.4, 0.8, 0.5, 0.5],
        "flag_active": [1, 1, 0, 0],
        "flag_empty": [0, 0, 0, 0],
    })

    sens = sensitivity_without(toy, flags=["flag_active", "flag_empty"])
    assert len(sens) == 3
    sens_map = sens.set_index("flag")
    empty_row = sens_map.loc["flag_empty"]
    assert empty_row["overall_rate_delta"] == pytest.approx(0.0)
    assert empty_row["rf_max_cell_delta"] == pytest.approx(0.0)
    assert empty_row["slow_trend_excess_delta"] == pytest.approx(0.0)
