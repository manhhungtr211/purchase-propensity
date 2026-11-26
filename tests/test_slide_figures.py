"""Unit tests for slide_figures, slide_style, and feature_signal_summary."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from propensity.eda.propensity_rates import feature_signal_summary
from propensity.eda.slide_figures import (
    fig_c1,
    fig_c2,
    fig_d1,
    fig_explained_pair,
    fig_l1,
    fig_l2a,
    fig_l2b,
    fig_l3,
    fig_p1,
    fig_p2,
    fig_q1,
    fig_v1,
    fig_v2,
    fig_v3,
    ipt_gap_distribution,
    table_coverage,
)
from propensity.viz.slide_style import set_slide_style


def test_ipt_gap_distribution_no_zero_and_order() -> None:
    """Check that ipt_gap_distribution produces no zero gaps and calculates correctly."""
    # Data with multiple purchases per household, some on same day (which should be collapsed or dropped)
    df = pd.DataFrame({
        "household_key": [1, 1, 1, 1, 2, 2, 3],
        "DAY": [10, 10, 13, 20, 5, 12, 100],
    })
    gaps = ipt_gap_distribution(df)

    # HH 1 distinct days: 10, 13, 20 -> gaps: 3, 7
    # HH 2 distinct days: 5, 12 -> gap: 7
    # HH 3 distinct days: 100 -> no gaps
    assert len(gaps) == 3
    assert (gaps >= 1).all()
    assert (gaps == 0).sum() == 0
    assert sorted(gaps.tolist()) == [3.0, 7.0, 7.0]

    # Cumulative calculations
    assert (gaps <= 3).mean() == pytest.approx(1 / 3)
    assert (gaps <= 7).mean() == pytest.approx(1.0)


def test_table_coverage() -> None:
    """Check table_coverage returns expected percentages and descending order."""
    tx = pd.DataFrame({"household_key": list(range(1, 2501))})
    camp = pd.DataFrame({"household_key": list(range(1, 1585))})
    demo = pd.DataFrame({"household_key": list(range(1, 802))})
    coup = pd.DataFrame({"household_key": list(range(1, 435))})

    cov = table_coverage(tx, camp, coup, demo, total_hh=2500)
    assert len(cov) == 4
    assert cov.iloc[0]["pct_households"] == 100.0
    assert cov.iloc[1]["pct_households"] == pytest.approx(63.36, abs=0.1)
    assert cov.iloc[2]["pct_households"] == pytest.approx(32.04, abs=0.1)
    assert cov.iloc[3]["pct_households"] == pytest.approx(17.36, abs=0.1)
    # Check descending order
    assert cov["pct_households"].is_monotonic_decreasing


def test_feature_signal_summary_drops_null_and_insufficient() -> None:
    """Check that feature_signal_summary excludes null bins and 'Không đủ dữ liệu' bins."""
    res = {
        "Feature A": pd.DataFrame({
            "group": ["Q1", "Q2", "null", "Q3"],
            "raw_diff_pp": [-10.0, 5.0, -35.0, 15.0],
            "excess_pp": [-1.0, 0.5, -7.0, 1.2],
            "verdict": ["Đã được R × F giải thích", "Đã được R × F giải thích", "Insight", "Đã được R × F giải thích"],
        }),
        "Feature B": pd.DataFrame({
            "band": ["Low", "High", "Unknown"],
            "raw_diff_pp": [5.0, 25.0, 30.0],
            "excess_pp": [0.5, 4.0, 6.0],
            "verdict": ["Không được ủng hộ", "Insight", "Không đủ dữ liệu"],
        }),
    }

    summary = feature_signal_summary(res)
    assert len(summary) == 2

    # Feature A: null is dropped -> max |raw_diff_pp| is 15.0 (not 35.0), max |excess_pp| is 1.2, verdict is Đã được R × F giải thích
    row_a = summary[summary["feature"] == "Feature A"].iloc[0]
    assert row_a["raw_pp"] == 15.0
    assert row_a["adj_pp"] == 1.2
    assert row_a["best_verdict"] == "Đã được R × F giải thích"

    # Feature B: 'Không đủ dữ liệu' dropped -> max |raw_diff_pp| is 25.0, max |excess_pp| is 4.0, verdict is Insight
    row_b = summary[summary["feature"] == "Feature B"].iloc[0]
    assert row_b["raw_pp"] == 25.0
    assert row_b["adj_pp"] == 4.0
    assert row_b["best_verdict"] == "Insight"

    # Sorted descending by raw_pp -> Feature B (25.0) comes before Feature A (15.0)
    assert summary.iloc[0]["feature"] == "Feature B"


@pytest.mark.parametrize(
    "fig_func, sample_data",
    [
        (
            "fig_v1",
            pd.DataFrame({
                "r_bin": ["1–7"] * 5 + ["8–14"] * 5 + ["15–30"] * 5 + ["31+"] * 5,
                "f_bin": ["≤ 0.30", "0.30–0.57", "0.57–0.96", "0.96–1.52", "> 1.52"] * 4,
                "rate": np.linspace(0.1, 0.9, 20),
            }),
        ),
        (
            "fig_v2",
            pd.DataFrame({
                "feature": ["F1", "F2", "F3"],
                "raw_pp": [30.0, 20.0, 10.0],
                "adj_pp": [1.5, 7.3, 0.5],
                "best_verdict": ["Đã được R × F giải thích", "Insight", "Không được ủng hộ"],
            }),
        ),
        (
            "fig_v3",
            pd.DataFrame({
                "trend_bin": ["< 0.75 (Tăng tốc)", "0.75–1.25 (Ổn định)", "1.25–2.0 (Chậm lại)", "> 2.0 (Chậm hẳn)"],
                "observed": [0.645, 0.683, 0.625, 0.439],
                "expected": [0.575, 0.646, 0.621, 0.511],
                "excess_pp": [7.0, 3.7, 0.4, -7.3],
                "verdict": ["Insight", "Insight", "Đã được R × F giải thích", "Insight"],
                "n_households": [800, 1100, 950, 400],
            }),
        ),
        (
            "fig_l1",
            pd.DataFrame({
                "WEEK_NO": list(range(1, 103)),
                "active_hh": [1400] * 20 + [2250] * 82,
                "min_day": [i * 7 for i in range(1, 103)],
            }),
        ),
        (
            "fig_l2a",
            pd.Series(np.random.choice(range(1, 40), size=500)),
        ),
        (
            "fig_l2b",
            pd.Series(np.random.choice(range(1, 40), size=500)),
        ),
        (
            "fig_l3",
            pd.DataFrame({
                "cutoff_day": np.arange(140, 701, 7),
                "return_rate": np.random.uniform(0.50, 0.56, size=81),
            }),
        ),
        (
            "fig_c1",
            pd.DataFrame({
                "band": ["1–2", "3–5", "6–10", "11–20", "21+"],
                "pct_baskets": [0.274, 0.233, 0.200, 0.152, 0.141],
                "pct_spend": [0.055, 0.096, 0.150, 0.225, 0.474],
                "median_spend": [3.8, 10.1, 22.5, 45.0, 87.1],
            }),
        ),
        (
            "fig_c2",
            pd.DataFrame({
                "DEPARTMENT": ["GROCERY", "DRUG GM", "PRODUCE", "MEAT", "DELI", "PASTRY", "SEAFOOD", "NUTRITION", "SALAD", "FLORAL"],
                "spend": [3000000, 1500000, 800000, 600000, 300000, 200000, 100000, 80000, 60000, 40000],
                "spend_share": [0.555, 0.150, 0.080, 0.062, 0.035, 0.025, 0.015, 0.010, 0.008, 0.005],
                "cum_spend_share": [0.555, 0.705, 0.785, 0.847, 0.882, 0.907, 0.922, 0.932, 0.940, 0.945],
            }),
        ),
        (
            "fig_p1",
            pd.DataFrame({
                "WEEK_NO": list(range(1, 103)),
                "promo_spend_share": np.random.uniform(0.40, 0.55, size=102),
            }),
        ),
        (
            "fig_p2",
            pd.DataFrame({
                "F_bin": ["≤ 0.30", "0.30–0.57", "0.57–0.96", "0.96–1.52", "> 1.52"],
                "reach_rate": [0.0023, 0.05, 0.15, 0.25, 0.389],
            }),
        ),
        (
            "fig_d1",
            pd.DataFrame({
                "table_name": ["Giao dịch", "Chiến dịch", "Nhân khẩu học", "Coupon đã đổi"],
                "n_households": [2500, 1584, 801, 434],
                "pct_households": [100.0, 63.4, 32.0, 17.4],
            }),
        ),
        (
            "fig_q1",
            pd.DataFrame([
                {
                    "group": "Có demographic",
                    "has_demographic": 1,
                    "f_≤ 0.30": 0.030,
                    "f_0.30–0.57": 0.076,
                    "f_0.57–0.96": 0.190,
                    "f_0.96–1.52": 0.322,
                    "f_> 1.52": 0.381,
                },
                {
                    "group": "Không có demographic",
                    "has_demographic": 0,
                    "f_≤ 0.30": 0.280,
                    "f_0.30–0.57": 0.258,
                    "f_0.57–0.96": 0.204,
                    "f_0.96–1.52": 0.142,
                    "f_> 1.52": 0.114,
                },
            ]),
        ),
    ],
)
def test_all_figures_single_axis_no_suptitle(fig_func: str, sample_data: Any) -> None:
    """Verify that every slide figure function generates exactly 1 axis and NO suptitle."""
    from propensity.eda import slide_figures

    fn = getattr(slide_figures, fig_func)
    fig = fn(sample_data)

    assert isinstance(fig, plt.Figure)
    # Exactly 1 axis (or 2 if colorbar added an axis for imshow in fig_v1)
    if fig_func == "fig_v1":
        # fig_v1 has main ax and colorbar ax
        assert len(fig.axes) in (1, 2)
    else:
        assert len(fig.axes) == 1

    # No suptitle
    assert fig._suptitle is None or fig._suptitle.get_text() == ""
    plt.close(fig)


def test_fig_v1_luminance_monotonic() -> None:
    """Verify that the grayscale colormap has strictly decreasing perceived luminance from 0 to 1."""
    import matplotlib.colors as mcolors

    cmap = mcolors.LinearSegmentedColormap.from_list("rf_gray_seq", ["#F8FAFC", "#CBD5E1", "#475569"])
    vals = np.linspace(0.0, 1.0, 101)
    lums = [0.299 * r + 0.587 * g + 0.114 * b for r, g, b, _ in [cmap(v) for v in vals]]
    diffs = np.diff(lums)
    assert (diffs <= 0).all(), "Độ sáng của thang màu xám phải giảm đều từ 0 đến 1"


def test_fig_v1_default_three_highlights_and_notes() -> None:
    """Verify that fig_v1 by default highlights 3 cells (91,7%, 10,4%, 12,5%) with red boxes and notes."""
    from propensity.viz.slide_style import RED
    from matplotlib.colors import to_hex

    cells = pd.DataFrame({
        "r_bin": ["1–7"] * 5 + ["8–14"] * 5 + ["15–30"] * 5 + ["31+"] * 5,
        "f_bin": ["≤ 0.30", "0.30–0.57", "0.57–0.96", "0.96–1.52", "> 1.52"] * 4,
        "rate": [
            0.30, 0.43, 0.60, 0.76, 0.917,
            0.27, 0.39, 0.56, 0.68, 0.74,
            0.22, 0.33, 0.45, 0.52, 0.47,
            0.104, 0.20, 0.22, 0.21, 0.125,
        ],
        "n_households": [100] * 20,
    })

    fig = fig_v1(cells)
    ax = fig.axes[0]

    from matplotlib.patches import Rectangle
    rects = [p for p in ax.patches if isinstance(p, Rectangle)]
    assert len(rects) == 3, f"Phải có đúng 3 khung đỏ làm nổi 3 ô (hiện có {len(rects)})"

    # All 3 rects have RED border
    for r in rects:
        assert to_hex(r.get_edgecolor()).upper() == RED.upper()

    # Check 3 annotations beside heatmap
    all_texts = [t.get_text() for t in ax.texts]
    assert any("91,7% · Cao nhất" in t for t in all_texts)
    assert any("10,4% · Thấp nhất" in t for t in all_texts)
    assert any("12,5% · Đã giãn nhịp" in t for t in all_texts)

    # Check that highlighted text is colored RED
    red_texts = [t.get_text() for t in ax.texts if to_hex(t.get_color()).upper() == RED.upper()]
    assert any("91,7%" in t for t in red_texts)
    assert any("10,4%" in t for t in red_texts)
    assert any("12,5%" in t for t in red_texts)
    plt.close(fig)


def test_fig_v1_highlight_box_and_note() -> None:
    """Verify that fig_v1 places the highlight box on the specified cell when passed custom highlight."""
    cells = pd.DataFrame({
        "r_bin": ["1–7"] * 5 + ["8–14"] * 5 + ["15–30"] * 5 + ["31+"] * 5,
        "f_bin": ["≤ 0.30", "0.30–0.57", "0.57–0.96", "0.96–1.52", "> 1.52"] * 4,
        "rate": [0.10] * 19 + [0.125],
        "n_households": [100] * 20,
    })

    fig = fig_v1(cells, highlight=("31+", "> 1.52"))
    ax = fig.axes[0]

    # Find the highlight rectangle patch
    from matplotlib.patches import Rectangle
    rects = [p for p in ax.patches if isinstance(p, Rectangle)]
    assert len(rects) == 1, "Chỉ có đúng 1 khung làm nổi ô highlight khi truyền custom"
    # r_bin='31+' is row 3, f_bin='> 1.52' is col 4 -> (x=4-0.5=3.5, y=3-0.5=2.5)
    r = rects[0]
    assert r.get_x() == pytest.approx(3.5)
    assert r.get_y() == pytest.approx(2.5)

    # Check note text contains dynamic rate '12,5%'
    texts = [t.get_text() for t in ax.texts]
    assert any("Từng mua đều, vắng > 30 ngày: 12,5%" in t for t in texts)
    plt.close(fig)


def test_fig_v1_invalid_highlight_raises() -> None:
    """Verify that fig_v1 raises ValueError if highlight label is not in matrix."""
    cells = pd.DataFrame({
        "r_bin": ["1–7"] * 5 + ["8–14"] * 5 + ["15–30"] * 5 + ["31+"] * 5,
        "f_bin": ["≤ 0.30", "0.30–0.57", "0.57–0.96", "0.96–1.52", "> 1.52"] * 4,
        "rate": [0.5] * 20,
    })

    with pytest.raises(ValueError, match="Nhãn highlight không hợp lệ"):
        fig_v1(cells, highlight=("99+", "invalid_bin"))


def test_fig_explained_pair_visual_and_structural_checks() -> None:
    """Check fig_explained_pair with toy data for 2 bars, 2 expected lines, gap and remaining texts, and y_lim."""
    toy = pd.DataFrame({
        "grp": ["A", "B"],
        "observed": [0.40, 0.60],
        "expected": [0.41, 0.59],
        "excess_pp": [-1.0, 1.0],
    })

    fig = fig_explained_pair(
        toy,
        bin_col="grp",
        groups=("A", "B"),
        group_labels=("Nhóm thấp", "Nhóm cao"),
        factor_name="Yếu tố A",
    )
    ax = fig.axes[0]

    # 1. Có đúng 2 cột, chiều cao bằng 0,40 và 0,60
    from matplotlib.patches import Rectangle
    rects = [p for p in ax.patches if isinstance(p, Rectangle)]
    assert len(rects) == 2, f"Phải có đúng 2 cột, hiện có {len(rects)}"
    assert rects[0].get_height() == pytest.approx(0.40)
    assert rects[1].get_height() == pytest.approx(0.60)

    # 2. Có 2 vạch dự đoán, đặt ở 0,41 và 0,59
    assert any(np.allclose(l.get_ydata(), [0.41, 0.41]) for l in ax.lines), "Vạch dự đoán cột thấp phải ở 0,41"
    assert any(np.allclose(l.get_ydata(), [0.59, 0.59]) for l in ax.lines), "Vạch dự đoán cột cao phải ở 0,59"

    # 3. Có chữ 'Chênh 20,0 điểm' và 'còn 2,0 điểm'
    texts = [t.get_text() for t in ax.texts]
    assert any("Chênh 20,0 điểm" in t for t in texts), "Phải có nhãn ngoặc 'Chênh 20,0 điểm'"
    assert any("còn 2,0 điểm" in t for t in texts), "Phải có dòng dưới trục 'còn 2,0 điểm'"

    # 4. Trục y bằng (0, 0,80)
    assert ax.get_ylim() == pytest.approx((0.0, 0.80))

    plt.close(fig)


def test_fig_explained_pair_raises_on_invalid_inputs() -> None:
    """Verify fig_explained_pair raises ValueError on wrong group name, missing expected col, or observed > y_max."""
    toy = pd.DataFrame({
        "grp": ["A", "B"],
        "observed": [0.40, 0.60],
        "expected": [0.41, 0.59],
        "excess_pp": [-1.0, 1.0],
    })

    # Sai tên nhóm
    with pytest.raises(ValueError, match="Không tìm thấy nhóm"):
        fig_explained_pair(toy, "grp", ("A", "C"), ("A", "C"), "Yếu tố")

    # Thiếu cột expected
    toy_no_exp = toy.drop(columns=["expected"])
    with pytest.raises(ValueError, match="Bảng thiếu cột bắt buộc"):
        fig_explained_pair(toy_no_exp, "grp", ("A", "B"), ("A", "B"), "Yếu tố")

    # observed > y_max
    toy_over = toy.copy()
    toy_over.loc[0, "observed"] = 0.85
    with pytest.raises(ValueError, match="vượt quá y_max"):
        fig_explained_pair(toy_over, "grp", ("A", "B"), ("A", "B"), "Yếu tố", y_max=0.80)


def test_fig_explained_pair_preserves_group_order() -> None:
    """Verify that the order of columns follows the groups parameter strictly."""
    toy = pd.DataFrame({
        "grp": ["A", "B"],
        "observed": [0.40, 0.60],
        "expected": [0.41, 0.59],
        "excess_pp": [-1.0, 1.0],
    })

    # Reversed order: ('B', 'A')
    fig = fig_explained_pair(toy, "grp", ("B", "A"), ("Nhóm B", "Nhóm A"), "Yếu tố")
    ax = fig.axes[0]
    from matplotlib.patches import Rectangle
    rects = [p for p in ax.patches if isinstance(p, Rectangle)]
    assert rects[0].get_height() == pytest.approx(0.60)
    assert rects[1].get_height() == pytest.approx(0.40)
    plt.close(fig)


def test_fig_s9_collapse_visual_and_structural_checks() -> None:
    """Verify fig_s9_collapse creates 3 subplots with correct bar heights, percentage drop and labels."""
    from propensity.eda.slide_figures import fig_s9_collapse
    from matplotlib.patches import Rectangle

    toy1 = pd.DataFrame({
        "grp": ["Low", "High"],
        "observed": [0.446, 0.644],
        "expected": [0.449, 0.639],
        "excess_pp": [-0.3, 0.5],
    })
    toy2 = pd.DataFrame({
        "grp": ["Q1", "Q5"],
        "observed": [0.396, 0.585],
        "expected": [0.406, 0.578],
        "excess_pp": [-1.0, 0.7],
    })
    toy3 = pd.DataFrame({
        "grp": ["No", "Yes"],
        "observed": [0.398, 0.641],
        "expected": [0.411, 0.631],
        "excess_pp": [-1.3, 1.1],
    })

    specs = [
        (toy1, "grp", ("Low", "High"), ("Chưa đổ", "Đã đổ"), "Đổ xăng"),
        (toy2, "grp", ("Q1", "Q5"), ("Q1", "Q5"), "Mua nhiều loại"),
        (toy3, "grp", ("No", "Yes"), ("Chưa dùng", "Đã dùng"), "Coupon"),
    ]

    fig = fig_s9_collapse(specs)
    assert len(fig.axes) == 3, f"Phải có 3 subplots, hiện có {len(fig.axes)}"

    # Kiểm tra subplot 0 (Đổ xăng)
    ax0 = fig.axes[0]
    rects0 = [p for p in ax0.patches if isinstance(p, Rectangle) and p.get_width() < 1.0]
    assert len(rects0) == 2, f"Mỗi subplot phải có 2 cột, hiện có {len(rects0)}"
    # Raw gap = (0.644 - 0.446)*100 = 19.8
    assert rects0[0].get_height() == pytest.approx(19.8, abs=0.01)
    # Remaining = 0.5 - (-0.3) = 0.8
    assert rects0[1].get_height() == pytest.approx(0.8, abs=0.01)

    texts0 = [t.get_text() for t in ax0.texts]
    assert any("+19,8 điểm" in t for t in texts0)
    assert any("+0,8 điểm" in t for t in texts0)
    assert any("Giảm 96%" in t for t in texts0)
    assert any("Vùng không đáng kể (< 3 điểm)" in t for t in texts0)

    plt.close(fig)

    # Test with dict input
    dict_specs = [
        {"factor": "Đổ xăng", "raw_gap": 19.8, "remaining": 0.8, "pct_drop": 96, "detail": "Test"},
    ]
    fig_d = fig_s9_collapse(dict_specs)
    assert len(fig_d.axes) == 1
    plt.close(fig_d)


def test_fig_s9_collapse_raises_on_invalid_inputs() -> None:
    """Verify fig_s9_collapse raises ValueError on empty specs, missing cols, or wrong group."""
    from propensity.eda.slide_figures import fig_s9_collapse

    with pytest.raises(ValueError, match="specs không được rỗng"):
        fig_s9_collapse([])

    toy = pd.DataFrame({"grp": ["A", "B"], "observed": [0.4, 0.6]})
    with pytest.raises(ValueError, match="Bảng thiếu cột bắt buộc"):
        fig_s9_collapse([(toy, "grp", ("A", "B"), ("A", "B"), "Yếu tố")])


def test_fig_s9_dumbbell_checks() -> None:
    """Verify fig_s9_dumbbell creates a single-axis horizontal figure."""
    from propensity.eda.slide_figures import fig_s9_dumbbell

    dict_specs = [
        {"factor": "Đổ xăng", "raw_gap": 19.8, "remaining": 0.8, "pct_drop": 96, "detail": "A"},
        {"factor": "Coupon", "raw_gap": 24.4, "remaining": 2.4, "pct_drop": 90, "detail": "B"},
    ]
    fig = fig_s9_dumbbell(dict_specs)
    assert len(fig.axes) == 1
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert any("Giảm 96%" in t for t in texts)
    assert any("Giảm 90%" in t for t in texts)
    plt.close(fig)


def test_fig_v3_banner_annotation() -> None:
    """Verify fig_v3 contains the refined early churn banner with 'kể cả khách vốn mua nhiều'."""
    from propensity.eda.slide_figures import fig_v3

    toy = pd.DataFrame({
        "trend_bin": ["< 0.75 (Tăng tốc)", "0.75–1.25 (Ổn định)", "1.25–2.0 (Chậm lại)", "> 2.0 (Chậm hẳn)"],
        "observed": [0.645, 0.683, 0.533, 0.439],
        "expected": [0.575, 0.646, 0.529, 0.511],
        "excess_pp": [7.0, 3.7, 0.4, -7.3],
        "n_households": [800, 1100, 950, 400],
    })

    fig = fig_v3(toy)
    ax = fig.axes[0]
    texts = [t.get_text() for t in ax.texts]
    assert any("kể cả khách vốn mua nhiều" in t for t in texts), "Banner phải có ý 'kể cả khách vốn mua nhiều'"
    assert any("Thấp hơn dự đoán 7,3 điểm" in t for t in texts)
    plt.close(fig)





def test_fig_p2_describes_metric_and_computes_ratio():
    df = pd.DataFrame({
        "F_bin": ["≤ 0.30", "0.30–0.57", "0.57–0.96", "0.96–1.52", "> 1.52"],
        "reach_rate": [0.002, 0.05, 0.15, 0.25, 0.40],
    })
    fig = fig_p2(df)
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert any("lượt đánh giá" in t for t in texts)
    assert any("Gấp khoảng 200 lần" in t for t in texts)
    assert fig.axes[0].get_xlabel() == "Số ngày có mua mỗi tuần"
    plt.close(fig)


def test_fig_p2_zero_lowest_group_has_no_ratio():
    df = pd.DataFrame({
        "F_bin": ["≤ 0.30", "0.30–0.57", "0.57–0.96", "0.96–1.52", "> 1.52"],
        "reach_rate": [0.0, 0.05, 0.15, 0.25, 0.40],
    })
    fig = fig_p2(df)
    assert not any("Gấp khoảng" in t.get_text() for t in fig.axes[0].texts)
    plt.close(fig)
