# coding=utf-8
"""Select features by correlation threshold (>, >=, <, <=) and plot the result."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from ._common import DatasetError, _axes, _check_column, _title

_VALID_OPS = (">", ">=", "<", "<=")
_VALID_METHODS = ("spearman", "pearson", "kendall")
_VALID_KINDS = ("auto", "heatmap", "pairs", "bar")


def _to_pandas(df: Any) -> pd.DataFrame:
    if isinstance(df, pd.DataFrame):
        return df
    if hasattr(df, "to_pandas") and callable(df.to_pandas):
        return df.to_pandas()
    raise DatasetError(f"Cần pandas hoặc polars DataFrame, nhận {type(df).__name__}.")


def _is_numeric_col(series: pd.Series) -> bool:
    return bool(
        pdt.is_numeric_dtype(series)
        and not pdt.is_bool_dtype(series)
        and not pdt.is_complex_dtype(series)
    )


def _compare(values: np.ndarray | pd.Series, op: str, threshold: float):
    if op == ">":
        return values > threshold
    if op == ">=":
        return values >= threshold
    if op == "<":
        return values < threshold
    if op == "<=":
        return values <= threshold
    raise DatasetError(f"op phải thuộc {_VALID_OPS}, nhận {op!r}.")


def _format_rule(op: str, threshold: float, use_abs: bool) -> str:
    lhs = "|r|" if use_abs else "r"
    return f"{lhs} {op} {threshold:g}"


def _validate_inputs(
    df: Any,
    threshold: float,
    op: str,
    method: str,
    use_abs: bool,
    target: str | None,
    columns: Sequence[str] | None,
    top_n: int | None,
) -> tuple[pd.DataFrame, list[str]]:
    pdf = _to_pandas(df)
    if pdf.columns.has_duplicates:
        dups = pdf.columns[pdf.columns.duplicated()].tolist()
        raise DatasetError(f"DataFrame có tên cột trùng: {dups}. Đổi tên trước.")
    if op not in _VALID_OPS:
        raise DatasetError(f"op phải thuộc {_VALID_OPS}, nhận {op!r}.")
    if method not in _VALID_METHODS:
        raise DatasetError(f"method phải thuộc {_VALID_METHODS}, nhận {method!r}.")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.number)) or not np.isfinite(threshold):
        raise DatasetError(f"threshold phải là số thực hữu hạn, nhận {threshold!r}.")
    thr = float(threshold)
    if use_abs and not (0.0 <= thr <= 1.0):
        raise DatasetError(f"Khi use_abs=True, threshold phải nằm trong [0, 1], nhận {threshold!r}.")
    if not use_abs and not (-1.0 <= thr <= 1.0):
        raise DatasetError(f"threshold phải nằm trong [-1, 1], nhận {threshold!r}.")
    if top_n is not None:
        if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)) or int(top_n) < 1:
            raise DatasetError(f"top_n phải là số nguyên >= 1 hoặc None, nhận {top_n!r}.")

    if target is not None:
        _check_column(pdf, target, name="target")
        if not _is_numeric_col(pdf[target]):
            raise DatasetError(f"Cột target '{target}' phải là kiểu số, nhận {pdf[target].dtype}.")

    if columns is not None:
        feature_cols: list[str] = []
        for col in columns:
            _check_column(pdf, col, name="column")
            if col == target:
                continue
            if not _is_numeric_col(pdf[col]):
                raise DatasetError(f"Cột '{col}' phải là kiểu số, nhận {pdf[col].dtype}.")
            if col not in feature_cols:
                feature_cols.append(col)
    else:
        feature_cols = [
            c for c in pdf.columns
            if c != target and _is_numeric_col(pdf[c])
        ]

    min_cols = 1 if target is not None else 2
    if len(feature_cols) < min_cols:
        raise DatasetError(
            f"Cần ít nhất {min_cols} cột số để tính tương quan, chỉ tìm thấy {len(feature_cols)}."
        )
    return pdf, feature_cols


def select_correlated_features(
    df: pd.DataFrame,
    threshold: float = 0.8,
    *,
    op: str = ">=",
    method: str = "spearman",
    use_abs: bool = True,
    target: str | None = None,
    columns: Sequence[str] | None = None,
    top_n: int | None = None,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Chọn các feature thỏa mãn ngưỡng tương quan (`>`, `>=`, `<`, `<=`).

    Hỗ trợ 2 chế độ:
    1. `target=None` (mặc định): lọc các cặp `(feature_1, feature_2)` trong ma trận tương quan
       thỏa điều kiện `|r| op threshold` (hoặc `r op threshold` nếu `use_abs=False`).
    2. `target="ten_cot"`: lọc các feature có tương quan với cột `target` thỏa điều kiện.

    Parameters:
        df: pandas hoặc polars DataFrame.
        threshold: Ngưỡng tương quan (`[0, 1]` khi `use_abs=True`, `[-1, 1]` khi `use_abs=False`).
        op: Toán tử so sánh: `">"`, `">="`, `"<"`, `"<="`. Mặc định `">="`.
        method: Phương pháp tính tương quan: `"spearman"`, `"pearson"`, `"kendall"`. Mặc định `"spearman"`.
        use_abs: True (mặc định) so sánh theo giá trị tuyệt đối `|r|`; False so sánh theo `r` có dấu.
        target: Tên cột mục tiêu (nếu muốn lọc tương quan với target). Mặc định `None`.
        columns: Danh sách cột số cần xét. Mặc định `None` (tự động lấy tất cả cột số).
        top_n: Giới hạn tối đa số feature (khi `target!=None`) hoặc số cặp (khi `target=None`).

    Returns:
        selected_features: Danh sách tên feature thỏa ngưỡng.
        table: Bảng kết quả đã lọc và sắp xếp theo độ mạnh tương quan.
        corr_matrix: Ma trận tương quan con của các feature được chọn.
    """
    pdf, feature_cols = _validate_inputs(df, threshold, op, method, use_abs, target, columns, top_n)
    thr = float(threshold)

    if target is not None:
        x_num = pdf[feature_cols].replace([np.inf, -np.inf], np.nan).astype("float64")
        y_num = pdf[target].replace([np.inf, -np.inf], np.nan).astype("float64")
        if method == "spearman":
            corr_series = x_num.rank(na_option="keep").corrwith(y_num.rank(na_option="keep"))
        elif method == "pearson":
            corr_series = x_num.corrwith(y_num)
        else:
            corr_series = pd.Series(
                {c: x_num[c].corr(y_num, method="kendall") for c in feature_cols},
                dtype="float64",
            )
        corr_series = corr_series.dropna()
        metric = corr_series.abs() if use_abs else corr_series
        mask = _compare(metric, op, thr)
        matched = corr_series[mask]

        table = pd.DataFrame(
            {
                "feature": matched.index.astype(str),
                "corr": matched.values.astype(float),
                "abs_corr": np.abs(matched.values.astype(float)),
            }
        )
        ascending = op in ("<", "<=")
        sort_col = "abs_corr" if use_abs else "corr"
        table = table.sort_values(sort_col, ascending=ascending, kind="mergesort", ignore_index=True)
        if top_n is not None:
            table = table.head(int(top_n)).reset_index(drop=True)

        selected = table["feature"].tolist()
        if selected:
            sub_cols = selected + [target]
            sub_num = pdf[sub_cols].replace([np.inf, -np.inf], np.nan).astype("float64")
            corr_matrix = sub_num.corr(method=method)
        else:
            corr_matrix = pd.DataFrame()
        return selected, table, corr_matrix

    # Feature x feature mode
    x_num = pdf[feature_cols].replace([np.inf, -np.inf], np.nan).astype("float64")
    if method == "spearman":
        full_corr = x_num.rank(na_option="keep").corr()
    else:
        full_corr = x_num.corr(method=method)

    rows: list[dict[str, Any]] = []
    n_cols = len(feature_cols)
    vals = full_corr.to_numpy(dtype=float)
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            r = vals[i, j]
            if np.isnan(r):
                continue
            cmp_val = abs(r) if use_abs else r
            if _compare(cmp_val, op, thr):
                rows.append(
                    {
                        "feature_1": feature_cols[i],
                        "feature_2": feature_cols[j],
                        "corr": float(r),
                        "abs_corr": float(abs(r)),
                    }
                )

    table = pd.DataFrame(rows, columns=["feature_1", "feature_2", "corr", "abs_corr"])
    if not table.empty:
        ascending = op in ("<", "<=")
        sort_col = "abs_corr" if use_abs else "corr"
        table = table.sort_values(sort_col, ascending=ascending, kind="mergesort", ignore_index=True)
        if top_n is not None:
            table = table.head(int(top_n)).reset_index(drop=True)

    selected: list[str] = []
    for f1, f2 in zip(table["feature_1"], table["feature_2"]):
        if f1 not in selected:
            selected.append(str(f1))
        if f2 not in selected:
            selected.append(str(f2))

    corr_matrix = full_corr.loc[selected, selected].copy() if selected else pd.DataFrame()
    return selected, table, corr_matrix


def plot_correlation_threshold(
    df: pd.DataFrame,
    threshold: float = 0.8,
    *,
    op: str = ">=",
    method: str = "spearman",
    use_abs: bool = True,
    target: str | None = None,
    columns: Sequence[str] | None = None,
    top_n: int | None = None,
    kind: str = "auto",
    annot: bool = True,
    cmap: str = "RdBu_r",
    **params,
):
    """Chọn các feature theo ngưỡng tương quan (`>`, `>=`, `<`, `<=`) và vẽ biểu đồ tương ứng.

    Parameters:
        df: pandas hoặc polars DataFrame.
        threshold: Ngưỡng tương quan. Mặc định `0.8`.
        op: Toán tử so sánh: `">"`, `">="`, `"<"`, `"<="`. Mặc định `">="`.
        method: `"spearman"` (mặc định), `"pearson"`, hoặc `"kendall"`.
        use_abs: True (mặc định) lọc theo `|r|`; False lọc theo `r` có dấu.
        target: Tên cột target (nếu muốn lọc tương quan với target). Mặc định `None`.
        columns: Danh sách cột số cần xét. Mặc định `None`.
        top_n: Giới hạn số feature/cặp hiển thị tối đa. Mặc định `None`.
        kind: Kiểu biểu đồ: `"auto"` (`"heatmap"` khi `target=None`, `"bar"` khi có `target`),
              `"heatmap"` (ma trận tương quan các feature được chọn),
              `"pairs"` (bar ngang các cặp feature thỏa ngưỡng),
              `"bar"` (bar ngang tương quan với target).
        annot: Hiển thị giá trị số trên từng ô heatmap / thanh bar. Mặc định `True`.
        cmap: Bảng màu cho heatmap. Mặc định `"RdBu_r"`.
        **params:
            figsize: Kích thước figure `(w, h)`.
            ax: Axes có sẵn để vẽ (khi đó không dùng `figsize`).
            title: `None` = tự động, `""` = không tiêu đề.

    Returns:
        figure: matplotlib Figure
        table: DataFrame các feature hoặc cặp feature thỏa ngưỡng
    """
    if kind not in _VALID_KINDS:
        raise DatasetError(f"kind phải thuộc {_VALID_KINDS}, nhận {kind!r}.")

    selected, table, corr_matrix = select_correlated_features(
        df,
        threshold=threshold,
        op=op,
        method=method,
        use_abs=use_abs,
        target=target,
        columns=columns,
        top_n=top_n,
    )

    resolved_kind = ("bar" if target is not None else "heatmap") if kind == "auto" else kind
    if resolved_kind == "bar" and target is None:
        resolved_kind = "pairs"
    if resolved_kind == "pairs" and target is not None:
        resolved_kind = "bar"

    rule_str = _format_rule(op, float(threshold), use_abs)
    method_title = method.capitalize()

    if table.empty:
        figure, ax, _ = _axes(params, (8, 4))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            f"Không có feature nào thỏa mãn {method_title} {rule_str}",
            ha="center",
            va="center",
            fontsize=12,
            color="#475569",
            transform=ax.transAxes,
        )
        default_title = (
            f"{method_title} Correlation vs '{target}' ({rule_str})"
            if target is not None
            else f"{method_title} Feature Correlation ({rule_str})"
        )
        ax.set_title(_title(params, default_title), fontsize=13, fontweight="bold")
        return figure, table

    if resolved_kind == "bar":
        n = len(table)
        default_size = (10, max(4.2, 0.42 * n + 1.8))
        figure, ax, _ = _axes(params, default_size)
        colors = ["#1E40AF" if v >= 0 else "#DC2626" for v in table["corr"]]
        y_pos = np.arange(n)
        bars = ax.barh(y_pos, table["corr"], color=colors, edgecolor="white", alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(table["feature"], fontsize=9.5)
        ax.invert_yaxis()
        ax.axvline(0.0, color="#64748B", linewidth=1.0)
        if use_abs:
            ax.axvline(float(threshold), color="#D97706", linestyle="--", linewidth=1.3, label=f"±{threshold:g}")
            if float(threshold) > 0:
                ax.axvline(-float(threshold), color="#D97706", linestyle="--", linewidth=1.3)
        else:
            ax.axvline(float(threshold), color="#D97706", linestyle="--", linewidth=1.3, label=f"Ngưỡng = {threshold:g}")

        if annot:
            for bar, val in zip(bars, table["corr"]):
                offset = 0.015 if val >= 0 else -0.015
                ha = "left" if val >= 0 else "right"
                ax.text(
                    val + offset,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:+.3f}",
                    va="center",
                    ha=ha,
                    fontsize=9,
                    fontweight="bold",
                    color="#0F172A",
                )
        ax.set_xlim(-1.08, 1.08)
        ax.set_xlabel(f"{method_title} Correlation (r)")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True, fontsize=9)
        ax.set_title(
            _title(params, f"{method_title} Correlation vs '{target}' ({rule_str}, n={n})"),
            fontsize=12.5,
            fontweight="bold",
        )
        return figure, table

    if resolved_kind == "pairs":
        n = len(table)
        default_size = (11, max(4.2, 0.42 * n + 1.8))
        figure, ax, _ = _axes(params, default_size)
        pair_labels = [f"{a} × {b}" for a, b in zip(table["feature_1"], table["feature_2"])]
        colors = ["#1E40AF" if v >= 0 else "#DC2626" for v in table["corr"]]
        y_pos = np.arange(n)
        bars = ax.barh(y_pos, table["corr"], color=colors, edgecolor="white", alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(pair_labels, fontsize=9.2)
        ax.invert_yaxis()
        ax.axvline(0.0, color="#64748B", linewidth=1.0)
        if use_abs:
            ax.axvline(float(threshold), color="#D97706", linestyle="--", linewidth=1.3, label=f"±{threshold:g}")
            if float(threshold) > 0:
                ax.axvline(-float(threshold), color="#D97706", linestyle="--", linewidth=1.3)
        else:
            ax.axvline(float(threshold), color="#D97706", linestyle="--", linewidth=1.3, label=f"Ngưỡng = {threshold:g}")

        if annot:
            for bar, val in zip(bars, table["corr"]):
                offset = 0.015 if val >= 0 else -0.015
                ha = "left" if val >= 0 else "right"
                ax.text(
                    val + offset,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:+.3f}",
                    va="center",
                    ha=ha,
                    fontsize=9,
                    fontweight="bold",
                    color="#0F172A",
                )
        ax.set_xlim(-1.08, 1.08)
        ax.set_xlabel(f"{method_title} Correlation (r)")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True, fontsize=9)
        ax.set_title(
            _title(params, f"{method_title} Correlated Pairs ({rule_str}, {n} cặp)"),
            fontsize=12.5,
            fontweight="bold",
        )
        return figure, table

    # Heatmap mode (default for feature x feature)
    n_feat = len(corr_matrix)
    side = max(5.5, min(14.0, 0.72 * n_feat + 2.2))
    figure, ax, _ = _axes(params, (side + 1.2, side))
    data = corr_matrix.to_numpy(dtype=float)
    im = ax.imshow(data, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")
    figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=f"{method_title} r")

    labels = list(corr_matrix.columns)
    ticks = np.arange(n_feat)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    if annot and n_feat <= 25:
        for i in range(n_feat):
            for j in range(n_feat):
                val = data[i, j]
                if np.isnan(val):
                    continue
                txt_color = "#FFFFFF" if abs(val) >= 0.55 else "#0F172A"
                weight = "bold" if (i != j and _compare(abs(val) if use_abs else val, op, float(threshold))) else "normal"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight=weight)

    ax.set_title(
        _title(params, f"{method_title} Correlation Matrix ({rule_str} · {n_feat} features, {len(table)} cặp)"),
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    figure.tight_layout()
    return figure, table
