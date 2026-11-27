"""Preprocessing for the model matrix.

* ``select_model_columns`` builds ``X`` (implemented).
* ``fit_preprocessor`` / ``apply_preprocessor`` are placeholders to be written later:
  they will learn statistics on train only (null fill, winsorize bounds, log1p
  columns) and apply them unchanged to train, val and test.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from propensity.modeling.config import PreprocessConfig, preprocess_config


class PreprocessError(ValueError):
    """Raised when preprocessing inputs or configuration are invalid."""


@dataclass(frozen=True, slots=True)
class PreprocessParams:
    """Statistics learned on the train split (fields are added in ``fit_preprocessor``)."""


def fit_preprocessor(
    train: pd.DataFrame,
    config: PreprocessConfig = preprocess_config,
) -> PreprocessParams:
    """Learn preprocessing statistics from the train split only. Not implemented yet."""
    raise NotImplementedError("fit_preprocessor chưa được viết")


def apply_preprocessor(
    frame: pd.DataFrame,
    params: PreprocessParams,
) -> pd.DataFrame:
    """Apply learned statistics to any split without dropping rows. Not implemented yet."""
    raise NotImplementedError("apply_preprocessor chưa được viết")


def select_model_columns(
    frame: pd.DataFrame,
    config: PreprocessConfig = preprocess_config,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)``: feature matrix and target of ``frame``.

    ``X`` keeps the column order of ``frame`` with keys, target and split removed. If
    ``config.feature_columns`` is set, exactly those columns are returned (in that
    order); otherwise every column not listed in ``config.exclude_columns``. All feature
    columns must be numeric, boolean or pandas ``category``. ``y`` is
    ``config.target_col`` as ``int64`` (values 0/1, no nulls) and shares the index of ``X``.
    """
    if frame.empty:
        raise PreprocessError("Bảng đầu vào rỗng")

    target = config.target_col
    if target not in frame.columns:
        raise PreprocessError(f"Bảng thiếu cột nhãn {target!r}")
    if frame[target].isna().any() or not frame[target].isin((0, 1)).all():
        raise PreprocessError(f"Cột nhãn {target!r} chỉ được nhận giá trị 0 hoặc 1")

    if config.feature_columns is not None:
        missing = [c for c in config.feature_columns if c not in frame.columns]
        if missing:
            raise PreprocessError(f"Bảng thiếu cột feature: {missing}")
        columns = list(config.feature_columns)
    else:
        excluded = set(config.exclude_columns) | {target}
        columns = [c for c in frame.columns if c not in excluded]
        if not columns:
            raise PreprocessError("Không còn cột feature nào sau khi loại cột khóa/nhãn/split")

    non_numeric = [
        c
        for c in columns
        if not (
            is_numeric_dtype(frame[c])
            or is_bool_dtype(frame[c])
            or isinstance(frame[c].dtype, pd.CategoricalDtype)
        )
    ]
    if non_numeric:
        raise PreprocessError(
            f"Cột feature phải là số, bool hoặc category, nhưng có: {non_numeric}"
        )

    return frame[columns].copy(), frame[target].astype("int64").copy()
