"""Evaluation helpers used by ``notebooks/07_evaluate.ipynb``.

``feature_groups``   : assign each model feature to a named group (Core, Trend, Window, ...), for
                       ``shap_analysis.group_importance``.
``segment_metrics``  : binary metrics of the predictions inside bands of one column (e.g. the number of
                       purchase days a household already has at the cutoff).
``baskets_before_cutoff`` : number of baskets a household has on days strictly before each cutoff.
``plot_segment_auc`` : grouped horizontal bars of one metric per band, one series per model.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from propensity.features.config import OutputColumnsConfig
from propensity.modeling.search import binary_metrics

WINDOW_GROUP = "Window (đếm, tỷ lệ, volatility)"

#: bands of ``n_purchase_days_c`` (days with a purchase before the cutoff), as on the slides
PURCHASE_DAY_EDGES: tuple[float, ...] = (0, 10, 30, 60, 100, np.inf)
PURCHASE_DAY_LABELS: tuple[str, ...] = ("≤10", "11–30", "31–60", "61–100", ">100")

#: bands of the household's total basket count before the cutoff (1 basket or more)
BASKET_EDGES: tuple[float, ...] = (0, 20, 50, 100, 200, np.inf)
BASKET_LABELS: tuple[str, ...] = ("1-20 giỏ", "21-50 giỏ", "51-100 giỏ", "101-200 giỏ", "201+ giỏ")


def feature_groups(columns: Iterable[str]) -> dict[str, list[str]]:
    """Group ``columns`` by the feature families of ``OutputColumnsConfig``.

    Columns outside the named families are the rolling-window features (counts, ratios, volatility).
    Empty groups are omitted; order follows the config.
    """
    cfg = OutputColumnsConfig()
    named = {
        "Core RFM & Cadence": cfg.core_columns,
        "Trend": cfg.trend_columns,
        "Extended basket & dept": cfg.extended_columns,
        "Coupon": cfg.coupon_columns,
        "Household": cfg.household_columns,
        "Campaign": cfg.campaign_columns,
    }
    owner = {c: name for name, cols in named.items() for c in cols}
    groups: dict[str, list[str]] = {WINDOW_GROUP: [], **{name: [] for name in named}}
    for column in columns:
        groups[owner.get(column, WINDOW_GROUP)].append(column)
    return {name: cols for name, cols in groups.items() if cols}


def segment_metrics(
    frame: pd.DataFrame,
    segment_col: str,
    edges: Sequence[float] = PURCHASE_DAY_EDGES,
    labels: Sequence[str] = PURCHASE_DAY_LABELS,
    target_col: str = "target",
    prob_col: str = "y_prob",
    top_fraction: float = 0.1,
    include_lowest: bool = True,
) -> pd.DataFrame:
    """Metrics per band ``(edges[i], edges[i+1]]`` of ``segment_col``.

    One row per band: ``segment``, ``n``, ``positive_rate`` and the ``binary_metrics`` columns
    (ROC-AUC is NaN when a band has a single class). Rows with a missing segment value are skipped.
    """
    if len(edges) != len(labels) + 1:
        raise ValueError("edges phải nhiều hơn labels đúng 1 phần tử")
    for col in (segment_col, target_col, prob_col):
        if col not in frame.columns:
            raise ValueError(f"Bảng thiếu cột {col!r}")
    bands = pd.cut(frame[segment_col], bins=list(edges), labels=list(labels), include_lowest=include_lowest)
    rows = []
    for label in labels:
        part = frame[bands == label]
        row: dict[str, object] = {"segment": label, "n": int(len(part))}
        if part.empty:
            rows.append(row)
            continue
        row["positive_rate"] = float(part[target_col].mean())
        row.update(binary_metrics(part[target_col], part[prob_col], top_fraction))
        rows.append(row)
    return pd.DataFrame(rows).replace({None: np.nan})


def baskets_before_cutoff(
    baskets_df: pd.DataFrame,
    keys: pd.DataFrame,
    household_col: str = "household_key",
    day_col: str = "DAY",
    cutoff_col: str = "cutoff_day",
) -> pd.Series:
    """Baskets per household with ``DAY < cutoff`` for each row of ``keys`` (same index as ``keys``).

    Same rule as the features: only days strictly before the cutoff count, so nothing from the label
    window leaks in.
    """
    for frame, cols in ((baskets_df, (household_col, day_col)), (keys, (household_col, cutoff_col))):
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ValueError(f"Bảng thiếu cột {missing}")
    days = {
        hh: np.sort(g.to_numpy())
        for hh, g in baskets_df.groupby(household_col)[day_col]
    }
    out = pd.Series(0, index=keys.index, dtype="int64")
    for hh, rows in keys.groupby(household_col):
        arr = days.get(hh)
        if arr is not None:
            out.loc[rows.index] = np.searchsorted(arr, rows[cutoff_col].to_numpy(), side="left")
    return out


def plot_segment_auc(
    table: pd.DataFrame,
    metric: str = "roc_auc",
    title: str = "ROC - AUC",
    xlabel: str = "Nhóm khách hàng (đánh giá trên tập Test)",
    highlight: str | None = None,
    main_color: str = "#93C5FD",
    top_color: str = "#1E40AF",
    base_color: str = "#CBD5E1",
):
    """Grouped horizontal bars: one band per row, the first series in dark/light blue, others grey.

    ``table`` is long: columns ``segment``, ``series`` and ``metric``. ``highlight`` is the series
    whose best band is drawn in the dark colour (default: first series).
    """
    import matplotlib.pyplot as plt

    series = list(dict.fromkeys(table["series"]))
    segments = list(dict.fromkeys(table["segment"]))
    main = highlight or series[0]
    best = table[table["series"] == main].set_index("segment")[metric].idxmax()
    height = 0.3
    fig, ax = plt.subplots(figsize=(6.2, 0.95 * len(segments) + 1.6), dpi=150)
    for i, seg in enumerate(segments):
        y0 = len(segments) - 1 - i
        for j, name in enumerate(series):
            row = table[(table["segment"] == seg) & (table["series"] == name)]
            if row.empty:
                continue
            value = float(row[metric].iloc[0])
            color = (top_color if seg == best else main_color) if name == main else base_color
            y = y0 + (len(series) - 1) / 2 * (height + 0.04) - j * (height + 0.04)
            ax.barh(y, value, height=height, color=color)
            ax.text(value + 0.012, y, f"{value:.3f}".replace(".", ","), va="center", fontsize=9,
                    fontweight="bold" if name == main else "normal", color="#334155")
    ax.set_yticks(range(len(segments)))
    ax.set_yticklabels(segments[::-1], fontsize=10, fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(xlabel, fontsize=9, color="#475569")
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=30)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=top_color if n == main else base_color) for n in series]
    ax.legend(handles, series, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(series), frameon=False, fontsize=9)
    fig.tight_layout()
    return fig
