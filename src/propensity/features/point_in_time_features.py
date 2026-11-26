"""Point-in-time household features for purchase propensity.

Inputs are the two pre-joined tables produced by ``propensity.io.loader``:

* ``baskets_df``       - one row per valid basket (spend, items, perishable/private
  spend, gas-only and coupon flags, ``inter_shopping_day_gap``).
* ``household_day_df`` - one row per (household, DAY, DEPARTMENT) bought that day.

For a cutoff ``t0`` every feature uses only rows with ``DAY < t0`` (from the
household's first purchase day up to ``t0 - 1``). A household appears at ``t0``
only if ``first_purchase_day < t0``. Both tables must already contain valid
purchases only (``SALES_VALUE > 0`` is applied by the loader).
All schema definitions, feature groups, cutoff grid defaults, and calculation
thresholds are centralized in ``propensity.features.config``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from propensity.features.config import PointInTimeFeatureConfig, feature_config

logger = logging.getLogger(__name__)


class PointInTimeFeatureError(ValueError):
    """Raised when input data or arguments for feature extraction are invalid."""


class PointInTimeFeatureExtractor:
    """Build leakage-safe household features at one or many cutoffs."""

    def __init__(
        self,
        baskets_df: pd.DataFrame,
        household_day_df: pd.DataFrame,
        config: PointInTimeFeatureConfig = feature_config,
    ) -> None:
        """Validate both tables against ``config`` and precompute the shopping-day table."""
        self.config = config
        sc = config.schema
        self._validate_inputs(baskets_df, household_day_df)

        self._baskets = baskets_df[list(sc.baskets_required_columns)].sort_values(
            [sc.household_col, sc.day_col, sc.basket_col], ignore_index=True
        )
        self._hdays = (
            household_day_df[list(sc.household_day_required_columns)]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        self._days = self._build_shopping_days(self._baskets)
        self.max_day: int = int(self._days[sc.day_col].max())

    # ------------------------------------------------------------------ setup
    def _validate_inputs(
        self, baskets_df: pd.DataFrame, household_day_df: pd.DataFrame
    ) -> None:
        sc = self.config.schema
        missing_b = [c for c in sc.baskets_required_columns if c not in baskets_df.columns]
        if missing_b:
            raise PointInTimeFeatureError(
                f"baskets_df thiếu cột bắt buộc: {missing_b}. "
                f"Các cột hiện có: {list(baskets_df.columns)}"
            )
        missing_h = [
            c for c in sc.household_day_required_columns if c not in household_day_df.columns
        ]
        if missing_h:
            raise PointInTimeFeatureError(
                f"household_day_df thiếu cột bắt buộc: {missing_h}. "
                f"Các cột hiện có: {list(household_day_df.columns)}"
            )
        if baskets_df.empty:
            raise PointInTimeFeatureError("baskets_df rỗng")
        if baskets_df.duplicated([sc.household_col, sc.basket_col]).any():
            raise PointInTimeFeatureError(
                f"baskets_df bị trùng khóa ({sc.household_col}, {sc.basket_col})"
            )
        if (baskets_df[sc.basket_spend_col] <= sc.min_valid_basket_spend).any():
            raise PointInTimeFeatureError(
                f"baskets_df còn basket có {sc.basket_spend_col} <= "
                f"{sc.min_valid_basket_spend:g}; hãy lọc giao dịch hợp lệ trước"
            )

    def _build_shopping_days(self, baskets: pd.DataFrame) -> pd.DataFrame:
        """One row per (household, shopping day): day spend, trips, gap to previous day."""
        sc = self.config.schema
        return (
            baskets.groupby([sc.household_col, sc.day_col], sort=True)
            .agg(
                day_spend=(sc.basket_spend_col, "sum"),
                n_baskets=(sc.basket_col, "nunique"),
                **{sc.gap_col: (sc.gap_col, "first")},
            )
            .reset_index()
        )

    # ------------------------------------------------------------- public API
    def extract_features_for_cutoff(self, t0: int) -> pd.DataFrame:
        """Features for all households with ``first_purchase_day < t0``, using ``DAY < t0``."""
        if not isinstance(t0, (int, np.integer)) or t0 <= 0:
            raise PointInTimeFeatureError(f"t0 phải là số nguyên dương, nhận {t0!r}")
        t0 = int(t0)

        sc = self.config.schema
        core_cfg = self.config.core
        cols_cfg = self.config.columns
        hh_col = sc.household_col
        day_col = sc.day_col
        dpw = core_cfg.days_per_week

        hist = self._days.loc[self._days[day_col] < t0]
        if hist.empty:
            return self._empty_frame()

        g = hist.groupby(hh_col, sort=True)
        first_day = g[day_col].min()
        last_day = g[day_col].max()
        n_days = g[day_col].size()
        spend = g["day_spend"].sum()
        trips = g["n_baskets"].sum()

        feats = pd.DataFrame(index=first_day.index)
        feats["recency_c"] = t0 - last_day
        feats["tenure_c"] = t0 - first_day
        feats["n_purchase_days_c"] = n_days
        feats["F_c"] = n_days / (feats["tenure_c"] / float(dpw))

        weeks_active = (
            hist.assign(_week=hist[day_col] // dpw).groupby(hh_col)["_week"].nunique()
        )
        weeks_since_first = (t0 - 1) // dpw - first_day // dpw + 1
        feats["weekly_coverage_c"] = (weeks_active / weeks_since_first).clip(
            upper=core_cfg.max_weekly_coverage
        )
        feats["spend_per_trip_c"] = spend / trips.where(trips > 0)

        self._add_cadence_features(feats, hist, n_days)
        self._add_temporal_dynamics_features(feats, hist)
        self._add_extended_features(feats, t0)
        self._add_flags(feats)

        feats = feats.reset_index()
        feats.insert(1, cols_cfg.cutoff_col, t0)
        return feats[self._ordered_columns(feats.columns)].reset_index(drop=True)

    def extract_multi_cutoff_features(
        self, cutoffs: Sequence[int] | None = None
    ) -> pd.DataFrame:
        """Concatenate features across cutoffs; key (household_key, cutoff_day) is unique."""
        cutoffs = tuple(self.config.time.cutoffs if cutoffs is None else cutoffs)
        if not cutoffs:
            raise PointInTimeFeatureError("Danh sách cutoff rỗng")
        if len(set(cutoffs)) != len(cutoffs):
            raise PointInTimeFeatureError("Danh sách cutoff có giá trị trùng")

        key_cols = list(self.config.columns.key_columns)
        frames = [self.extract_features_for_cutoff(t0) for t0 in cutoffs]
        combined = pd.concat(frames, ignore_index=True)
        if combined.duplicated(key_cols).any():
            raise PointInTimeFeatureError(f"Khóa {tuple(key_cols)} bị trùng")
        combined = combined.sort_values(key_cols, ignore_index=True)
        logger.info(
            "Built features: %s rows across %s cutoffs.", f"{len(combined):,}", len(cutoffs)
        )
        return combined

    # ------------------------------------------------------- feature builders
    def _add_cadence_features(
        self, feats: pd.DataFrame, hist: pd.DataFrame, n_days: pd.Series
    ) -> None:
        """Inter-purchase-time (IPT) level, regularity and lapse ratio."""
        sc = self.config.schema
        hh_col, gap_col = sc.household_col, sc.gap_col
        cad_cfg = self.config.cadence

        gaps = hist.loc[hist[gap_col].notna(), [hh_col, gap_col]].copy()
        gaps["_sq"] = gaps[gap_col] ** 2
        gg = gaps.groupby(hh_col)
        n_gaps = gg[gap_col].count()
        gap_sum = gg[gap_col].sum()
        gap_sq = gg["_sq"].sum()
        gap_max = gg[gap_col].max()
        median_ipt = gg[gap_col].median()
        mean_ipt = gg[gap_col].mean()
        std_ipt = gg[gap_col].std()  # sample std (ddof=1)

        has_cv = n_days >= cad_cfg.min_days_for_cv
        feats["median_ipt_c"] = median_ipt
        feats["cv_ipt_c"] = (std_ipt / mean_ipt).where(has_cv)

        # CV after dropping the single longest gap.
        n1 = (n_gaps - 1).where(n_gaps >= cad_cfg.min_gaps_for_cv_drop_max)
        mean1 = (gap_sum - gap_max) / n1
        var1 = ((gap_sq - gap_max**2) - n1 * mean1**2) / (n1 - 1)
        feats["cv_drop_max_c"] = np.sqrt(var1.clip(lower=0)) / mean1

        q1 = gg[gap_col].quantile(cad_cfg.iqr_lower_quantile)
        q3 = gg[gap_col].quantile(cad_cfg.iqr_upper_quantile)
        feats["robust_cv_c"] = ((q3 - q1) / median_ipt).where(has_cv)

        feats["lapse_ratio_c"] = feats["recency_c"] / feats["median_ipt_c"]

    def _add_temporal_dynamics_features(
        self, feats: pd.DataFrame, hist: pd.DataFrame
    ) -> None:
        """``recent_ipt_ratio_c`` = mean(last k gaps) / median(earlier gaps)."""
        sc = self.config.schema
        hh_col, gap_col = sc.household_col, sc.gap_col
        trend_cfg = self.config.trend

        gaps = hist.loc[hist[gap_col].notna(), [hh_col, gap_col]].copy()
        from_end = gaps.groupby(hh_col).cumcount(ascending=False)
        recent_mask = from_end < trend_cfg.recent_gaps
        recent_mean = gaps.loc[recent_mask].groupby(hh_col)[gap_col].mean()
        prior_median = gaps.loc[~recent_mask].groupby(hh_col)[gap_col].median()
        n_gaps = gaps.groupby(hh_col)[gap_col].size()

        ratio = recent_mean / prior_median.where(prior_median > 0)
        ratio = ratio.where(
            n_gaps.reindex(ratio.index) >= trend_cfg.min_gaps_for_trend
        )
        feats["recent_ipt_ratio_c"] = ratio

    def _add_extended_features(self, feats: pd.DataFrame, t0: int) -> None:
        """Basket characteristics (``baskets_df``) and department mix (``household_day_df``)."""
        sc = self.config.schema
        hh_col, day_col = sc.household_col, sc.day_col
        ext_cfg = self.config.extended

        # --- basket-level characteristics, DAY < t0 -------------------------
        hb = self._baskets.loc[self._baskets[day_col] < t0]
        g = hb.groupby(hh_col, sort=True)
        total_spend = g[sc.basket_spend_col].sum()

        feats["median_basket_spend_c"] = g[sc.basket_spend_col].median()
        feats["median_basket_items_c"] = g[sc.basket_items_col].median()
        feats["mean_basket_departments_c"] = g[sc.n_departments_col].mean()
        feats["perishable_basket_share_c"] = g[sc.has_perishable_col].mean()
        feats["perishable_spend_share_c"] = (
            g[sc.perishable_spend_col].sum() / total_spend
        )
        feats["private_spend_share_c"] = g[sc.private_spend_col].sum() / total_spend
        feats["gas_only_basket_share_c"] = g[sc.is_gas_only_col].mean()
        feats["coupon_basket_share_c"] = g[sc.used_coupon_col].mean()
        feats["n_stores_c"] = g[sc.store_col].nunique()

        # Last basket spend vs the household's median of earlier baskets.
        from_end = g.cumcount(ascending=False)
        last_spend = hb.loc[from_end == 0].set_index(hh_col)[sc.basket_spend_col]
        prior_median = (
            hb.loc[from_end > 0].groupby(hh_col)[sc.basket_spend_col].median()
        )
        ratio = last_spend / prior_median.reindex(last_spend.index)
        ratio = ratio.where(
            g.size().reindex(ratio.index) >= ext_cfg.min_baskets_for_last_basket_ratio
        )
        feats["last_basket_ratio_c"] = ratio

        # --- department mix, DAY < t0 ---------------------------------------
        hd = self._hdays.loc[self._hdays[day_col] < t0]
        feats["n_departments_c"] = hd.groupby(hh_col)[sc.department_col].nunique()

        counts = hd.groupby([hh_col, sc.department_col]).size()
        share = counts / counts.groupby(level=0).transform("sum")
        entropy = -(share * np.log(share) / np.log(ext_cfg.entropy_log_base)).groupby(
            level=0
        ).sum()
        feats["dept_entropy_c"] = entropy

    def _add_flags(self, feats: pd.DataFrame) -> None:
        """0/1 flags marking short history and structurally missing features."""
        flag_cfg = self.config.flags
        dtype = flag_cfg.flag_dtype
        feats["flag_short_history"] = (
            feats["tenure_c"] < flag_cfg.short_history_days
        ).astype(dtype)
        feats["flag_no_ipt"] = feats["median_ipt_c"].isna().astype(dtype)
        feats["flag_no_cv"] = feats["cv_ipt_c"].isna().astype(dtype)
        feats["flag_no_trend"] = feats["recent_ipt_ratio_c"].isna().astype(dtype)

    # ---------------------------------------------------------------- helpers
    def _ordered_columns(self, present: Sequence[str]) -> list[str]:
        present_set = set(present)
        return [
            c for c in self.config.columns.all_ordered_columns if c in present_set
        ]

    def _empty_frame(self) -> pd.DataFrame:
        cols = list(self.config.columns.empty_frame_columns)
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols})
