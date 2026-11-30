"""Pure-EDA analysis of how household_demographic relates to the 7-day purchase label.

Evaluates strictly on Train cutoffs (cutoff_day <= 532) with past-only 90-day
basket counts (zero modeling baseline / zero leakage):
1. Coverage effect: Has demographic profile (801 hh) vs No profile (1,695 hh)
   stratified across 4 past-90-day frequency bands.
2. Within-profile effect (801 hh): Household size (1-4 members vs 5+ members)
   stratified across the exact same 4 frequency bands — consistent direction
   across all bands, smaller than coverage effect and shrinking among heavy shoppers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from propensity.io.loader import load_processed_tables

FREQ_BAND_DEFS: tuple[tuple[str, int | None, int | None], ...] = (
    ("Tất cả hộ", None, None),
    ("Đi ít\n(1–5 giỏ / 90n)", 1, 5),
    ("Đi vừa\n(6–15 giỏ)", 6, 15),
    ("Đi nhiều\n(≥ 16 giỏ)", 16, None),
)


@dataclass(frozen=True, slots=True)
class DemographicEdaSummary:
    """Pure-EDA summary of coverage effect and within-profile household-size effect."""

    n_cutoffs: int
    overall_positive_rate: float
    coverage_bands: pd.DataFrame
    size_bands: pd.DataFrame
    coverage_mannwhitney_p: float
    size_mannwhitney_p: float


def attach_past_90d_baskets(
    panel: pd.DataFrame,
    baskets_df: pd.DataFrame,
    window_days: int = 90,
) -> pd.DataFrame:
    """Count strictly historical baskets in [cutoff_day - window_days, cutoff_day - 1]."""
    hh_days = {
        hh: np.sort(grp["DAY"].to_numpy())
        for hh, grp in baskets_df[["household_key", "DAY"]].groupby("household_key")
    }
    hhs = panel["household_key"].to_numpy()
    cuts = panel["cutoff_day"].to_numpy()
    counts = np.zeros(len(panel), dtype=np.int32)
    for i in range(len(panel)):
        arr = hh_days.get(hhs[i])
        if arr is not None:
            lo = np.searchsorted(arr, cuts[i] - window_days, side="left")
            hi = np.searchsorted(arr, cuts[i], side="left")
            counts[i] = hi - lo
    return panel.assign(n_baskets_90d=counts)


def load_train_demographic_panel(
    predictions_path: Path,
    processed_dir: Path,
    demographic_path: Path,
    split: str = "train",
) -> pd.DataFrame:
    """Load Train household-cutoff labels with past 90-day basket counts and demographics."""
    preds = pd.read_parquet(predictions_path)
    target_candidates = [
        c for c in preds.columns if c not in ("household_key", "cutoff_day", "split", "y_prob")
    ]
    if not target_candidates:
        raise ValueError("Không tìm thấy cột nhãn target trong predictions_path.")
    target_col = target_candidates[0]

    panel = preds.loc[preds["split"] == split, ["household_key", "cutoff_day", target_col]].rename(
        columns={target_col: "label"}
    ).copy()

    baskets_df, _ = load_processed_tables(processed_dir)
    panel = attach_past_90d_baskets(panel, baskets_df, window_days=90)

    demo_raw = pd.read_csv(demographic_path)
    panel = panel.merge(demo_raw, on="household_key", how="left", validate="many_to_one")
    panel["has_demographic"] = panel["AGE_DESC"].notna().astype("int8")
    return panel


def _stratified_binary_table(
    df: pd.DataFrame,
    flag_col: str,
    n_cutoffs: int,
    band_defs: tuple[tuple[str, int | None, int | None], ...] = FREQ_BAND_DEFS,
) -> pd.DataFrame:
    """Compare label positive rate of flag==1 vs flag==0 across 4 past-90-day frequency bands."""
    rows: list[dict[str, object]] = []
    for label_band, lo, hi in band_defs:
        sub = df
        if lo is not None:
            sub = sub.loc[sub["n_baskets_90d"] >= lo]
        if hi is not None:
            sub = sub.loc[sub["n_baskets_90d"] <= hi]

        g1 = sub.loc[sub[flag_col] == 1]
        g0 = sub.loc[sub[flag_col] == 0]
        r1 = float(g1["label"].mean()) if len(g1) else float("nan")
        r0 = float(g0["label"].mean()) if len(g0) else float("nan")

        rows.append(
            {
                "band": label_band,
                "rate_1": r1,
                "rate_0": r0,
                "gap_pp": (r1 - r0) * 100.0,
                "avg_hh_1": len(g1) / n_cutoffs,
                "avg_hh_0": len(g0) / n_cutoffs,
                "rows_1": len(g1),
                "rows_0": len(g0),
            }
        )
    return pd.DataFrame(rows)


def compute_demographic_eda_summary(panel: pd.DataFrame) -> DemographicEdaSummary:
    """Compute frequency-stratified comparisons for coverage and household size (1-4 vs 5+)."""
    required = {
        "household_key",
        "cutoff_day",
        "label",
        "n_baskets_90d",
        "has_demographic",
        "HOUSEHOLD_SIZE_DESC",
    }
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"Panel thiếu các cột bắt buộc: {sorted(missing)}")

    n_cutoffs = int(panel["cutoff_day"].nunique())
    overall_rate = float(panel["label"].mean())

    # 1. All households: has_demographic == 1 vs 0
    cov_bands = _stratified_binary_table(panel, "has_demographic", n_cutoffs)
    hh_cov = panel.groupby(["household_key", "has_demographic"], as_index=False)["label"].mean()
    _, cov_p = stats.mannwhitneyu(
        hh_cov.loc[hh_cov["has_demographic"] == 1, "label"],
        hh_cov.loc[hh_cov["has_demographic"] == 0, "label"],
    )

    # 2. Within 801 households with demographic profile: 1-4 members vs 5+ members
    known = panel.loc[panel["has_demographic"] == 1].copy()
    known["is_size_1_4"] = known["HOUSEHOLD_SIZE_DESC"].isin(["1", "2", "3", "4"]).astype("int8")
    size_band_defs = (
        ("Tất cả\n(801 hộ)", None, None),
        ("Đi ít\n(1–5 giỏ / 90n)", 1, 5),
        ("Đi vừa\n(6–15 giỏ)", 6, 15),
        ("Đi nhiều\n(≥ 16 giỏ)", 16, None),
    )
    size_bands = _stratified_binary_table(known, "is_size_1_4", n_cutoffs, band_defs=size_band_defs)
    hh_sz = known.groupby(["household_key", "is_size_1_4"], as_index=False)["label"].mean()
    _, sz_p = stats.mannwhitneyu(
        hh_sz.loc[hh_sz["is_size_1_4"] == 1, "label"],
        hh_sz.loc[hh_sz["is_size_1_4"] == 0, "label"],
    )

    return DemographicEdaSummary(
        n_cutoffs=n_cutoffs,
        overall_positive_rate=overall_rate,
        coverage_bands=cov_bands,
        size_bands=size_bands,
        coverage_mannwhitney_p=float(cov_p),
        size_mannwhitney_p=float(sz_p),
    )


def _draw_paired_band_panel(
    ax: plt.Axes,
    bdf: pd.DataFrame,
    label_1: str,
    label_0: str,
    color_1: str,
    color_0: str,
    title: str,
    show_ylabel: bool = True,
) -> None:
    """Draw one paired vertical bar panel matching the clean reference visual style."""
    x = np.arange(len(bdf))
    w = 0.36
    p1 = bdf["rate_1"].to_numpy() * 100.0
    p0 = bdf["rate_0"].to_numpy() * 100.0

    ax.bar(x - w / 2, p1, width=w, color=color_1, edgecolor="white", lw=1.0, label=label_1, zorder=3)
    ax.bar(x + w / 2, p0, width=w, color=color_0, edgecolor="white", lw=1.0, label=label_0, zorder=3)
    ax.axvline(0.5, color="#CBD5E1", lw=1.1, zorder=2)

    for i, row in bdf.iterrows():
        ax.text(
            i, 102.5, f"chênh {row['gap_pp']:.1f} điểm", ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color="#1E293B",
        )
        ax.text(i - w / 2, p1[i] + 1.8, f"{p1[i]:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1E293B")
        ax.text(i + w / 2, p0[i] + 1.8, f"{p0[i]:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1E293B")
        ax.text(i - w / 2, 3.0, f"{row['avg_hh_1']:,.0f}\nhộ", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E293B")
        ax.text(i + w / 2, 3.0, f"{row['avg_hh_0']:,.0f}\nhộ", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#FFFFFF")

    ax.set_xticks(x)
    ax.set_xticklabels(bdf["band"].tolist(), fontsize=8.8, color="#334155")
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    if show_ylabel:
        ax.set_ylabel("Tỷ lệ quay lại trong 7 ngày (%)", fontsize=10, fontweight="600")
    ax.set_title(title, fontsize=11.0, fontweight="bold", pad=24)
    ax.grid(axis="y", color="#EEF2F6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.8)


def plot_demographic_eda_impact(
    summary: DemographicEdaSummary,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot matching side-by-side paired bar charts for coverage and household size."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=150, sharey=True)
    fig.patch.set_facecolor("#FFFFFF")

    _draw_paired_band_panel(
        ax1,
        summary.coverage_bands,
        label_1="Có khai báo nhân khẩu học",
        label_0="Không khai báo",
        color_1="#CBD5E1",
        color_0="#D95F02",
        title="1. Toàn bộ 2.500 hộ: Có khai báo vs Không khai báo",
        show_ylabel=True,
    )
    _draw_paired_band_panel(
        ax2,
        summary.size_bands,
        label_1="Hộ 1–4 người",
        label_0="Hộ đông 5+ người",
        color_1="#CBD5E1",
        color_0="#1E40AF",
        title="2. Nội bộ 801 hộ có hồ sơ: Quy mô 1–4 vs 5+ người",
        show_ylabel=False,
    )

    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def main() -> None:
    """Run pure-EDA demographic impact analysis on Train cutoffs and save figure."""
    root = Path(__file__).resolve().parents[3]
    panel = load_train_demographic_panel(
        predictions_path=root / "reports" / "training" / "registry" / "v021" / "predictions.parquet",
        processed_dir=root / "data" / "processed",
        demographic_path=root / "data" / "raw" / "Dunnhumby" / "hh_demographic.csv",
        split="train",
    )
    summary = compute_demographic_eda_summary(panel)
    print(f"=== 1. Coverage Effect ({summary.n_cutoffs} Train cutoffs, Mann-Whitney p={summary.coverage_mannwhitney_p:.3e}) ===")
    print(summary.coverage_bands[["band", "rate_1", "rate_0", "gap_pp", "avg_hh_1", "avg_hh_0"]].round(4).to_string(index=False))
    print(f"\n=== 2. Household Size 1-4 vs 5+ ({summary.n_cutoffs} Train cutoffs, Mann-Whitney p={summary.size_mannwhitney_p:.3g}) ===")
    print(summary.size_bands[["band", "rate_1", "rate_0", "gap_pp", "avg_hh_1", "avg_hh_0"]].round(4).to_string(index=False))

    out_fig = root / "reports" / "figures" / "demographic_label_impact.png"
    fig = plot_demographic_eda_impact(summary, save_path=out_fig)
    plt.close(fig)
    print(f"\nSaved figure to: {out_fig}")


if __name__ == "__main__":
    main()
