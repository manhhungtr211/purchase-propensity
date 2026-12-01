"""Point-in-time binary purchase labels on ``[d, d + H - 1]``.

Input is ``baskets_df`` from ``propensity.data.loader`` (valid baskets with ``SALES_VALUE > 0``).
At cutoff ``d`` (grid ``140..700`` step ``7``), eligible households satisfy
``first_purchase_day < d`` (matching ``PointInTimeFeatureExtractor``) and ``target = 1``
iff the household has at least one purchase in ``[d, d + H - 1]`` (``[d, d + 6]`` for ``H = 7``).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from propensity.config.features import PointInTimeLabelConfig, label_config

logger = logging.getLogger(__name__)


class PointInTimeLabelError(ValueError):
    """Raised when input data or cutoff/horizon arguments for label generation are invalid."""


class PointInTimeLabelExtractor:
    """Build leakage-safe binary target labels ``(household_key, cutoff_day, target)``."""

    def __init__(
        self,
        baskets_df: pd.DataFrame,
        config: PointInTimeLabelConfig = label_config,
    ) -> None:
        self.config = config
        sc = config.schema
        self._validate_inputs(baskets_df)

        days = (
            baskets_df[[sc.household_col, sc.day_col]]
            .drop_duplicates()
            .sort_values([sc.day_col, sc.household_col], ignore_index=True)
        )
        self._day_values: np.ndarray = days[sc.day_col].to_numpy(dtype="int64")
        self._hh_values: np.ndarray = days[sc.household_col].to_numpy()

        first = days.groupby(sc.household_col, sort=True)[sc.day_col].min()
        self._households: np.ndarray = first.index.to_numpy()
        self._first_days: np.ndarray = first.to_numpy(dtype="int64")
        self.max_day: int = int(self._day_values[-1])

    def _validate_inputs(self, baskets_df: pd.DataFrame) -> None:
        sc = self.config.schema
        missing = [c for c in sc.required_columns if c not in baskets_df.columns]
        if missing:
            raise PointInTimeLabelError(f"baskets_df thiếu cột bắt buộc: {missing}")
        if baskets_df.empty:
            raise PointInTimeLabelError("baskets_df rỗng")
        if baskets_df.duplicated([sc.household_col, sc.basket_col]).any():
            raise PointInTimeLabelError(
                f"baskets_df bị trùng khóa ({sc.household_col}, {sc.basket_col})"
            )
        if (baskets_df[sc.basket_spend_col] <= sc.min_valid_basket_spend).any():
            raise PointInTimeLabelError(
                f"baskets_df còn basket có {sc.basket_spend_col} <= "
                f"{sc.min_valid_basket_spend:g}; hãy lọc giao dịch hợp lệ trước"
            )

    def extract_labels_for_cutoff(
        self,
        t0: int,
        horizon_days: int | None = None,
    ) -> pd.DataFrame:
        """Binary target for households with ``first_purchase_day < t0`` on ``[t0, t0 + H - 1]``."""
        if isinstance(t0, bool) or not isinstance(t0, (int, np.integer)) or t0 <= 0:
            raise PointInTimeLabelError(f"t0 phải là số nguyên dương, nhận {t0!r}")
        t0 = int(t0)

        h = self.config.time.prediction_window_days if horizon_days is None else horizon_days
        if isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h <= 0:
            raise PointInTimeLabelError(f"horizon_days phải là số nguyên dương, nhận {h!r}")
        window_end = t0 + int(h) - 1

        if self.config.enforce_complete_window and window_end > self.max_day:
            raise PointInTimeLabelError(
                f"Cửa sổ nhãn [{t0}, {window_end}] vượt quá max_day ({self.max_day})"
            )

        elig_hh = self._households[self._first_days < t0]
        if elig_hh.size == 0:
            raise PointInTimeLabelError(f"Không có hộ nào mua hàng trước cutoff t0={t0}")

        lo = int(np.searchsorted(self._day_values, t0, side="left"))
        hi = int(np.searchsorted(self._day_values, window_end, side="right"))
        active_hh = self._hh_values[lo:hi]

        sc = self.config.schema
        cols = self.config.columns
        return pd.DataFrame(
            {
                sc.household_col: elig_hh,
                cols.cutoff_col: np.full(elig_hh.shape, t0, dtype="int64"),
                cols.target_col: np.isin(elig_hh, active_hh).astype(cols.target_dtype),
            }
        )[list(cols.all_ordered_columns)]

    def extract_multi_cutoff_labels(
        self,
        cutoffs: Sequence[int] | None = None,
        horizon_days: int | None = None,
    ) -> pd.DataFrame:
        """Concatenate labels across cutoffs; key ``(household_key, cutoff_day)`` is unique."""
        cutoffs = tuple(self.config.time.cutoffs if cutoffs is None else cutoffs)
        if not cutoffs or len(set(cutoffs)) != len(cutoffs):
            raise PointInTimeLabelError("Danh sách cutoff rỗng hoặc bị trùng")

        cols = self.config.columns
        key_cols = list(cols.key_columns)
        frames = [
            self.extract_labels_for_cutoff(t0, horizon_days=horizon_days) for t0 in cutoffs
        ]
        combined = pd.concat(frames, ignore_index=True).sort_values(
            key_cols, ignore_index=True
        )
        logger.info(
            "Built labels: %s rows across %d cutoffs (%.2f%% positive rate).",
            f"{len(combined):,}",
            len(cutoffs),
            float(combined[cols.target_col].mean()) * 100.0,
        )
        return combined
