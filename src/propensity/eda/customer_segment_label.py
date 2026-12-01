"""Chia (hộ × mốc snapshot) thành nhóm theo hành vi quá khứ và so sánh tỷ lệ nhãn.

Quy tắc chống rò rỉ:
- Đơn vị phân tích là (hộ, mốc snapshot): F, số ngày từ lần mua đầu, số giỏ và recency đều đổi theo
  mốc nên một hộ có thể thuộc nhóm khác nhau ở các mốc khác nhau.
- Ngưỡng chia nhóm (quantile) CHỈ được fit trên Train; Val/Test chỉ dùng ngưỡng đó để kiểm tra
  độ ổn định, không tham gia chọn ngưỡng hay rút kết luận.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd

from propensity.eda.customer_label_relation import _wilson_score_interval
from propensity.data.purchases import valid_purchase_lines

SHORT_HISTORY_LABEL: Final = "Lịch sử ngắn (<28 ngày)"

# Tên hiển thị bằng tiếng Việt đời thường cho từng chiều chia nhóm.
SEGMENT_DIMENSIONS: Final[dict[str, dict[str, Any]]] = {
    "F_c": {
        "title": "Tỷ lệ mua trong 7 ngày tới theo tần suất mua (số ngày mua mỗi tuần)",
        "xlabel": "Tần suất mua: số ngày có mua mỗi tuần, tính đến mốc dự đoán",
        "integer": False,
    },
    "tenure": {
        "title": "Tỷ lệ mua trong 7 ngày tới theo số ngày kể từ lần mua đầu tiên",
        "xlabel": "Số ngày kể từ lần mua đầu tiên đến mốc dự đoán",
        "integer": True,
    },
    "n_baskets_c": {
        "title": "Tỷ lệ mua trong 7 ngày tới theo số giỏ đã mua trước mốc dự đoán",
        "xlabel": "Số giỏ hàng đã mua trước mốc dự đoán (tích lũy)",
        "integer": True,
    },
    "recency": {
        "title": "Tỷ lệ mua trong 7 ngày tới theo số ngày kể từ lần mua gần nhất",
        "xlabel": "Số ngày kể từ lần mua gần nhất đến mốc dự đoán",
        "integer": True,
    },
}


class SegmentLabelError(ValueError):
    """Raised when inputs for segment analysis are invalid or violate the leakage rule."""


@dataclass(frozen=True)
class SegmentConfig:
    """Split boundaries and binning parameters (mirrors modeling temporal split)."""

    train_end_cutoff: int = 532
    val_end_cutoff: int = 616
    n_quantiles: int = 5
    min_tenure_days: int = 28
    recency_edges: tuple[float, ...] = (0.0, 3.0, 7.0, 14.0, 30.0, float("inf"))
    min_group_n: int = 200
    train_name: str = "train"
    val_name: str = "val"
    test_name: str = "test"


def assign_split(panel: pd.DataFrame, config: SegmentConfig | None = None) -> pd.DataFrame:
    """Add ``split`` column by cutoff day: train <= train_end < val <= val_end < test."""
    cfg = config or SegmentConfig()
    if "cutoff_day" not in panel.columns:
        raise SegmentLabelError("Thiếu cột cutoff_day")
    out = panel.copy()
    split = np.where(
        out["cutoff_day"] <= cfg.train_end_cutoff,
        cfg.train_name,
        np.where(out["cutoff_day"] <= cfg.val_end_cutoff, cfg.val_name, cfg.test_name),
    )
    out["split"] = pd.Categorical(
        split, categories=[cfg.train_name, cfg.val_name, cfg.test_name], ordered=True
    )
    return out


def add_basket_count(panel: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    """Add ``n_baskets_c`` = số giỏ hợp lệ có DAY < cutoff_day của từng (hộ, mốc)."""
    required = {"household_key", "BASKET_ID", "DAY", "SALES_VALUE"}
    missing = required - set(transactions.columns)
    if missing:
        raise SegmentLabelError(f"Thiếu cột giao dịch: {missing}")
    valid = valid_purchase_lines(transactions)
    baskets = valid[["household_key", "BASKET_ID", "DAY"]].drop_duplicates()
    days_by_hh = {
        h: np.sort(g["DAY"].to_numpy()) for h, g in baskets.groupby("household_key")
    }

    out = panel.copy()
    counts = np.zeros(len(out), dtype=np.int64)
    positions = np.arange(len(out))
    for h, idx in out.groupby("household_key").indices.items():
        days = days_by_hh.get(h)
        if days is None:
            continue
        counts[positions[idx]] = np.searchsorted(days, out["cutoff_day"].to_numpy()[idx], side="left")
    out["n_baskets_c"] = counts
    return out


# Cùng 5 nhóm với biểu đồ "số hộ và số giỏ theo số giỏ mỗi hộ" (slide 6); thêm nhóm 0 giỏ
# cho hộ chưa có giỏ nào trong giai đoạn Train (hộ xuất hiện lần đầu ở Val/Test).
HOUSEHOLD_BASKET_EDGES: Final = np.array([-np.inf, 0.0, 20.0, 50.0, 100.0, 200.0, np.inf])


def add_household_basket_group(
    panel: pd.DataFrame,
    transactions: pd.DataFrame,
    max_day_exclusive: int = 532,
    edges: np.ndarray | None = None,
) -> pd.DataFrame:
    """Gắn ``hh_baskets`` (số giỏ hợp lệ của hộ, DAY < max_day_exclusive) và ``hh_baskets_grp``.

    Đây là phân nhóm MÔ TẢ cấp hộ để nối bảng "số giỏ tập trung" với nhãn: số giỏ lấy cả
    giai đoạn Train nên với mốc snapshot sớm nó đã chứa giỏ SAU mốc đó. Vì vậy chỉ dùng để
    đọc mối liên hệ, KHÔNG dùng làm đặc trưng dự đoán (đặc trưng đúng là ``n_baskets_c``).
    """
    required = {"household_key", "BASKET_ID", "DAY", "SALES_VALUE"}
    missing = required - set(transactions.columns)
    if missing:
        raise SegmentLabelError(f"Thiếu cột giao dịch: {missing}")
    if "household_key" not in panel.columns:
        raise SegmentLabelError("Thiếu cột household_key")
    e = HOUSEHOLD_BASKET_EDGES if edges is None else np.asarray(edges, dtype=float)

    valid = valid_purchase_lines(transactions)
    valid = valid[valid["DAY"] < max_day_exclusive]
    per_hh = valid[["household_key", "BASKET_ID"]].drop_duplicates().groupby("household_key").size()

    out = panel.copy()
    out["hh_baskets"] = out["household_key"].map(per_hh).fillna(0).astype(np.int64)
    out["hh_baskets_grp"] = pd.cut(
        out["hh_baskets"], bins=e, labels=_edge_labels(e, True), right=True, include_lowest=True
    )
    return out


def _edge_labels(edges: np.ndarray, integer: bool) -> list[str]:
    """Readable labels for right-closed bins (lo, hi]."""
    labels: list[str] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if np.isinf(hi):
            labels.append(f"{int(lo) + 1}+" if integer else f"> {lo:.2f}")
        elif np.isinf(lo):
            labels.append(f"≤ {int(hi)}" if integer else f"≤ {hi:.2f}")
        elif integer:
            a, b = int(lo) + 1, int(hi)
            labels.append(str(b) if a >= b else f"{a}–{b}")
        else:
            labels.append(f"{lo:.2f}–{hi:.2f}")
    return labels


def fit_segment_edges(
    train: pd.DataFrame, config: SegmentConfig | None = None
) -> dict[str, np.ndarray]:
    """Fit group edges on TRAIN rows only. Raises if non-train rows are passed."""
    cfg = config or SegmentConfig()
    if "split" in train.columns:
        others = set(train["split"].astype(str).unique()) - {cfg.train_name}
        if others:
            raise SegmentLabelError(
                f"Ngưỡng chia nhóm chỉ được fit trên Train, nhưng dữ liệu có thêm: {sorted(others)}"
            )
    interior_q = np.linspace(0.0, 1.0, cfg.n_quantiles + 1)[1:-1]
    edges: dict[str, np.ndarray] = {}
    for col, meta in SEGMENT_DIMENSIONS.items():
        if col not in train.columns:
            raise SegmentLabelError(f"Thiếu cột {col}")
        if col == "recency":
            edges[col] = np.asarray(cfg.recency_edges, dtype=float)
            continue
        values = train[col]
        if col == "F_c":
            values = values[train["tenure"] >= cfg.min_tenure_days]
        values = values.dropna()
        if values.empty:
            raise SegmentLabelError(f"Không có dữ liệu Train để fit ngưỡng cho {col}")
        method = "higher" if meta["integer"] else "linear"
        interior = np.unique(np.quantile(values.to_numpy(), interior_q, method=method))
        edges[col] = np.concatenate([[-np.inf], interior, [np.inf]])
    return edges


def apply_segment_edges(
    df: pd.DataFrame,
    edges: dict[str, np.ndarray],
    config: SegmentConfig | None = None,
) -> pd.DataFrame:
    """Add ordered categorical column ``{dim}_grp`` for each dimension using fixed edges."""
    cfg = config or SegmentConfig()
    out = df.copy()
    for col, e in edges.items():
        integer = SEGMENT_DIMENSIONS[col]["integer"]
        labels = _edge_labels(e, integer)
        cats = pd.cut(out[col], bins=e, labels=labels, right=True, include_lowest=True)
        if col == "F_c":
            cats = cats.cat.add_categories([SHORT_HISTORY_LABEL])
            cats = cats.where(~(out["tenure"] < cfg.min_tenure_days), SHORT_HISTORY_LABEL)
        out[f"{col}_grp"] = cats
    return out


def label_rate_by_segment(
    df: pd.DataFrame,
    group_col: str,
    label_col: str = "target",
    split_col: str = "split",
) -> pd.DataFrame:
    """Return rate, n, n_households and Wilson 95% CI per (group, split)."""
    for c in (group_col, label_col, split_col, "household_key"):
        if c not in df.columns:
            raise SegmentLabelError(f"Thiếu cột {c}")
    agg = (
        df.groupby([group_col, split_col], observed=True)
        .agg(
            n=(label_col, "size"),
            n_pos=(label_col, "sum"),
            n_households=("household_key", "nunique"),
        )
        .reset_index()
        .rename(columns={group_col: "group", split_col: "split"})
    )
    agg["rate"] = agg["n_pos"] / agg["n"]
    ci = [_wilson_score_interval(int(k), int(n)) for k, n in zip(agg["n_pos"], agg["n"])]
    agg["ci_low"] = [c[0] for c in ci]
    agg["ci_high"] = [c[1] for c in ci]
    return agg.sort_values(["group", "split"]).reset_index(drop=True)


def summarize_spread(
    rate_tables: dict[str, pd.DataFrame], min_n: int = 200
) -> pd.DataFrame:
    """Spread (max - min rate, điểm %) across groups per dimension and split."""
    rows: list[dict[str, Any]] = []
    for dim, tbl in rate_tables.items():
        for split, sub in tbl.groupby("split", observed=True):
            ok = sub[sub["n"] >= min_n]
            if len(ok) < 2:
                continue
            hi = ok.loc[ok["rate"].idxmax()]
            lo = ok.loc[ok["rate"].idxmin()]
            rows.append(
                {
                    "dimension": dim,
                    "split": str(split),
                    "spread_pp": float((hi["rate"] - lo["rate"]) * 100.0),
                    "n_groups": int(len(ok)),
                    "low_group": str(lo["group"]),
                    "high_group": str(hi["group"]),
                }
            )
    return pd.DataFrame(rows)


def stability_vs_train(rate_tbl: pd.DataFrame, min_n: int = 200) -> pd.DataFrame:
    """Per group: Train/Val/Test rate side by side and the gap vs Train (điểm %)."""
    wide = rate_tbl.pivot(index="group", columns="split", values="rate")
    sizes = rate_tbl.pivot(index="group", columns="split", values="n")
    out = pd.DataFrame(index=wide.index)
    for s in wide.columns:
        out[f"rate_{s}"] = wide[s]
        out[f"n_{s}"] = sizes[s]
    for s in ("val", "test"):
        if f"rate_{s}" in out.columns and "rate_train" in out.columns:
            ok = (out[f"n_{s}"] >= min_n) & (out["n_train"] >= min_n)
            out[f"{s}_minus_train_pp"] = np.where(
                ok, (out[f"rate_{s}"] - out["rate_train"]) * 100.0, np.nan
            )
    return out.reset_index()


def rate_by_group_within_strata(
    df: pd.DataFrame,
    group_col: str,
    strata_col: str,
    label_col: str = "target",
    split_col: str = "split",
    split: str = "train",
    min_n: int = 200,
) -> pd.DataFrame:
    """Rate per group inside each stratum (e.g. F tier); cells with n < min_n are masked."""
    sub = df[df[split_col].astype(str) == split]
    tbl = (
        sub.groupby([strata_col, group_col], observed=True)[label_col]
        .agg(n="size", rate="mean")
        .reset_index()
        .rename(columns={strata_col: "stratum", group_col: "group"})
    )
    tbl.loc[tbl["n"] < min_n, "rate"] = np.nan
    return tbl


def within_strata_spread(tbl: pd.DataFrame) -> pd.DataFrame:
    """Spread (điểm %) of group rates inside each stratum."""
    rows: list[dict[str, Any]] = []
    for stratum, sub in tbl.groupby("stratum", observed=True):
        ok = sub.dropna(subset=["rate"])
        if len(ok) < 2:
            continue
        rows.append(
            {
                "stratum": str(stratum),
                "spread_pp": float((ok["rate"].max() - ok["rate"].min()) * 100.0),
                "n_groups": int(len(ok)),
            }
        )
    return pd.DataFrame(rows)


def basket_concentration_deciles(
    transactions: pd.DataFrame,
    n_groups: int = 10,
    max_day_exclusive: int | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Mức độ tập trung giỏ hàng: chia hộ thành ``n_groups`` nhóm bằng nhau theo số giỏ.

    Nhóm 1 = ít giỏ nhất, nhóm cuối = nhiều giỏ nhất. Chỉ tính giỏ hợp lệ (SALES_VALUE > 0);
    ``max_day_exclusive`` giới hạn DAY < giá trị này (ví dụ 532 để chỉ dùng giai đoạn Train).
    Đây là thống kê mô tả cấp hộ, KHÔNG dùng làm đặc trưng và không nối trực tiếp với nhãn.
    Trả về (bảng theo nhóm, tóm tắt: gini, top_group_share, share_of_top20pct).
    """
    required = {"household_key", "BASKET_ID", "DAY", "SALES_VALUE"}
    missing = required - set(transactions.columns)
    if missing:
        raise SegmentLabelError(f"Thiếu cột giao dịch: {missing}")
    if n_groups < 2:
        raise SegmentLabelError("n_groups phải >= 2")

    valid = valid_purchase_lines(transactions)
    if max_day_exclusive is not None:
        valid = valid[valid["DAY"] < max_day_exclusive]
    baskets = valid[["household_key", "BASKET_ID"]].drop_duplicates()
    per_hh = baskets.groupby("household_key").size().rename("n_baskets").reset_index()
    if len(per_hh) < n_groups:
        raise SegmentLabelError("Số hộ ít hơn số nhóm cần chia")

    # rank(method="first") để các hộ bằng số giỏ vẫn chia được thành nhóm kích thước gần bằng nhau
    ranks = per_hh["n_baskets"].rank(method="first")
    per_hh["group"] = pd.qcut(ranks, q=n_groups, labels=range(1, n_groups + 1)).astype(int)

    tbl = (
        per_hh.groupby("group")
        .agg(
            n_households=("household_key", "size"),
            baskets=("n_baskets", "sum"),
            min_baskets=("n_baskets", "min"),
            median_baskets=("n_baskets", "median"),
            max_baskets=("n_baskets", "max"),
        )
        .reset_index()
    )
    total = float(tbl["baskets"].sum())
    tbl["share_of_baskets"] = tbl["baskets"] / total
    tbl["cum_share_of_baskets"] = tbl["share_of_baskets"].cumsum()
    tbl["cum_share_of_households"] = tbl["n_households"].cumsum() / float(tbl["n_households"].sum())

    sorted_v = np.sort(per_hh["n_baskets"].to_numpy(dtype=float))
    n = len(sorted_v)
    gini = float((2.0 * np.sum((np.arange(1, n + 1)) * sorted_v) / (n * sorted_v.sum())) - (n + 1.0) / n)
    top20_n = max(int(round(n * 0.2)), 1)
    summary = {
        "gini": gini,
        "top_group_share": float(tbl["share_of_baskets"].iloc[-1]),
        "share_of_top20pct": float(sorted_v[-top20_n:].sum() / sorted_v.sum()),
        "n_households": float(n),
        "total_baskets": total,
    }
    return tbl, summary
