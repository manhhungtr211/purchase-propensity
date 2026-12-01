"""Lịch sử mua và Recency của MỘT NHÓM ngành hàng (ví dụ nhóm tươi sống) so với nhãn quay lại 7 ngày.

Quy tắc chống rò rỉ: mọi đặc trưng chỉ dùng giao dịch hợp lệ có DAY < cutoff_day của từng dòng panel;
nhãn (target) đã được tính trong khung [cutoff, cutoff + 6] ở ``build_customer_cutoff_panel``.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd

from propensity.eda.customer_label_relation import _wilson_score_interval
from propensity.purchases import valid_purchase_lines

# Hàng tươi sống thô: rau củ quả, thịt, hải sản (không gồm DELI/PASTRY là đồ chế biến sẵn).
FRESH_DEPARTMENTS: Final[tuple[str, ...]] = (
    "PRODUCE",
    "MEAT",
    "MEAT-PCKGD",
    "SEAFOOD",
    "SEAFOOD-PCKGD",
)
RECENCY_EDGES: Final[tuple[float, ...]] = (0.0, 3.0, 7.0, 14.0, 30.0, float("inf"))
RECENCY_LABELS: Final[tuple[str, ...]] = ("1–3", "4–7", "8–14", "15–30", ">30 / chưa mua")


class GroupRecencyError(ValueError):
    """Raised when inputs for the group history analysis are invalid."""


def add_group_history(
    panel: pd.DataFrame,
    transactions: pd.DataFrame,
    product: pd.DataFrame,
    departments: tuple[str, ...] = FRESH_DEPARTMENTS,
    window_days: int = 30,
) -> pd.DataFrame:
    """Thêm ``grp_recency`` (ngày từ lần mua nhóm gần nhất, NaN nếu chưa từng) và ``grp_has_window``.

    ``grp_has_window`` = 1 nếu có mua nhóm trong ``[cutoff - window_days, cutoff - 1]``.
    """
    need_tx = {"household_key", "DAY", "PRODUCT_ID", "SALES_VALUE"}
    if need_tx - set(transactions.columns):
        raise GroupRecencyError(f"Thiếu cột giao dịch: {need_tx - set(transactions.columns)}")
    if {"PRODUCT_ID", "DEPARTMENT"} - set(product.columns):
        raise GroupRecencyError("product cần có PRODUCT_ID và DEPARTMENT")
    if {"household_key", "cutoff_day"} - set(panel.columns):
        raise GroupRecencyError("panel cần có household_key và cutoff_day")
    if window_days < 1:
        raise GroupRecencyError("window_days phải >= 1")

    dept = product[["PRODUCT_ID", "DEPARTMENT"]].copy()
    dept["DEPARTMENT"] = dept["DEPARTMENT"].astype(str).str.strip()
    keep = dept[dept["DEPARTMENT"].isin(departments)]["PRODUCT_ID"].unique()
    lines = valid_purchase_lines(transactions)
    lines = lines[lines["PRODUCT_ID"].isin(keep)]
    days_by_hh = {
        h: np.sort(g["DAY"].unique())
        for h, g in lines[["household_key", "DAY"]].groupby("household_key")
    }

    out = panel.copy()
    rec = np.full(len(out), np.nan)
    has = np.zeros(len(out), dtype=np.int8)
    cutoff = out["cutoff_day"].to_numpy()
    for h, idx in out.groupby("household_key").indices.items():
        days = days_by_hh.get(h)
        if days is None:
            continue
        pos = np.searchsorted(days, cutoff[idx], side="left")  # số ngày mua có DAY < cutoff
        last = np.where(pos > 0, days[np.clip(pos - 1, 0, None)], np.nan)
        rec[idx] = cutoff[idx] - last
        lo = np.searchsorted(days, cutoff[idx] - window_days, side="left")
        has[idx] = (pos - lo > 0).astype(np.int8)
    out["grp_recency"] = rec
    out["grp_has_window"] = has
    return out


def _rate_row(sub: pd.DataFrame, label_col: str) -> dict[str, Any]:
    n = int(len(sub))
    k = int(sub[label_col].sum())
    lo, hi = _wilson_score_interval(k, n) if n else (np.nan, np.nan)
    return {"n": n, "n_pos": k, "rate": k / n if n else np.nan, "ci_low": lo, "ci_high": hi}


def rate_by_group_purchase(
    df: pd.DataFrame, flag_col: str = "grp_has_window", label_col: str = "target"
) -> pd.DataFrame:
    """Tỷ lệ quay lại của hộ có mua nhóm (flag=1) so với không mua (flag=0), kèm chênh (điểm %)."""
    for c in (flag_col, label_col):
        if c not in df.columns:
            raise GroupRecencyError(f"Thiếu cột {c}")
    rows = []
    for flag, name in ((1, "Có mua"), (0, "Không mua")):
        sub = df[df[flag_col] == flag]
        if sub.empty:
            continue
        rows.append({"group": name, **_rate_row(sub, label_col)})
    tbl = pd.DataFrame(rows)
    if len(tbl) == 2:
        tbl["gap_pp"] = (tbl.loc[0, "rate"] - tbl.loc[1, "rate"]) * 100.0
    return tbl


def rate_by_group_recency(
    df: pd.DataFrame,
    rec_col: str = "grp_recency",
    label_col: str = "target",
    edges: tuple[float, ...] = RECENCY_EDGES,
    labels: tuple[str, ...] = RECENCY_LABELS,
) -> pd.DataFrame:
    """Tỷ lệ quay lại theo số ngày từ lần mua nhóm gần nhất; NaN (chưa mua) gom vào bin cuối."""
    for c in (rec_col, label_col):
        if c not in df.columns:
            raise GroupRecencyError(f"Thiếu cột {c}")
    rec = df[rec_col].fillna(np.inf)
    cats = pd.cut(rec, bins=list(edges), labels=list(labels), right=True)
    rows = []
    for lab in labels:
        sub = df[cats == lab]
        rows.append({"group": lab, **_rate_row(sub, label_col)})
    return pd.DataFrame(rows)


def department_history_tables(
    panel: pd.DataFrame,
    transactions: pd.DataFrame,
    product: pd.DataFrame,
    departments: tuple[str, ...] = FRESH_DEPARTMENTS,
    window_days: int = 30,
    split: str | None = "train",
    min_n: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Lặp phân tích lịch sử mua / Recency cho TỪNG ngành trong ``departments``.

    Trả về 3 bảng dài (cột ``department``):
    - purchase: n_has, n_no, rate_has, rate_no, gap_pp (che NaN nếu một nhóm có n < min_n);
    - recency: tỷ lệ quay lại theo bin Recency của ngành (che NaN nếu n < min_n);
    - control: chênh Có mua − Không mua trong từng mức Recency chung.
    """
    if {"split"} - set(panel.columns) and split is not None:
        raise GroupRecencyError("panel cần có cột split")
    known = set(product["DEPARTMENT"].astype(str).str.strip()) if "DEPARTMENT" in product.columns else set()
    unknown = [d for d in departments if d not in known]
    if unknown:
        raise GroupRecencyError(f"Ngành không có trong product: {unknown}")
    base = panel if split is None else panel[panel["split"].astype(str) == split]
    if base.empty:
        raise GroupRecencyError("Không có dòng panel sau khi lọc split")

    purchase_rows: list[dict[str, Any]] = []
    recency_parts: list[pd.DataFrame] = []
    control_parts: list[pd.DataFrame] = []
    for dept in departments:
        h = add_group_history(base, transactions, product, (dept,), window_days)
        has, no = h[h["grp_has_window"] == 1], h[h["grp_has_window"] == 0]
        ok = len(has) >= min_n and len(no) >= min_n
        r_has = float(has["target"].mean()) if len(has) else np.nan
        r_no = float(no["target"].mean()) if len(no) else np.nan
        purchase_rows.append(
            {
                "department": dept,
                "n_has": int(len(has)),
                "n_no": int(len(no)),
                "rate_has": r_has,
                "rate_no": r_no,
                "gap_pp": (r_has - r_no) * 100.0 if ok else np.nan,
            }
        )
        rec = rate_by_group_recency(h)
        small = rec["n"] < min_n
        rec.loc[small, ["rate", "ci_low", "ci_high"]] = np.nan
        recency_parts.append(rec.assign(department=dept))
        control_parts.append(gap_within_overall_recency(h, min_n=min_n).assign(department=dept))
    return (
        pd.DataFrame(purchase_rows),
        pd.concat(recency_parts, ignore_index=True),
        pd.concat(control_parts, ignore_index=True),
    )


def gap_within_overall_recency(
    df: pd.DataFrame,
    flag_col: str = "grp_has_window",
    overall_col: str = "recency",
    label_col: str = "target",
    edges: tuple[float, ...] = RECENCY_EDGES,
    labels: tuple[str, ...] = RECENCY_LABELS,
    min_n: int = 200,
) -> pd.DataFrame:
    """Chênh tỷ lệ (Có mua − Không mua nhóm) TRONG từng mức Recency chung.

    Đây là kiểm soát cần thiết: nếu chênh vẫn lớn khi Recency chung như nhau thì thông tin
    của nhóm không chỉ là Recency chung. Ô có n < ``min_n`` bị che (NaN).
    """
    for c in (flag_col, overall_col, label_col):
        if c not in df.columns:
            raise GroupRecencyError(f"Thiếu cột {c}")
    cats = pd.cut(df[overall_col], bins=list(edges), labels=list(labels), right=True)
    rows = []
    for lab in labels:
        sub = df[cats == lab]
        has, no = sub[sub[flag_col] == 1], sub[sub[flag_col] == 0]
        ok = len(has) >= min_n and len(no) >= min_n
        rows.append(
            {
                "overall_recency": lab,
                "n_has": int(len(has)),
                "n_no": int(len(no)),
                "rate_has": float(has[label_col].mean()) if ok else np.nan,
                "rate_no": float(no[label_col].mean()) if ok else np.nan,
                "gap_pp": float((has[label_col].mean() - no[label_col].mean()) * 100.0) if ok else np.nan,
            }
        )
    return pd.DataFrame(rows)
