"""Point-in-time household features for purchase propensity.

Inputs are the two pre-joined tables produced by ``propensity.io.loader``:

* ``baskets_df``       - one row per valid basket (spend, items, perishable/private
  spend, gas-only and coupon flags, ``inter_shopping_day_gap``).
* ``household_day_df`` - one row per (household, DAY, DEPARTMENT) bought that day.

For a cutoff ``t0`` every feature uses only rows with ``DAY < t0`` (from the
household's first purchase day up to ``t0 - 1``). A household appears at ``t0``
only if ``first_purchase_day < t0``. Both tables must already contain valid
purchases only (``SALES_VALUE > 0`` is applied by the loader).

Optional raw tables add household features: ``demographics`` (static attributes,
assumed known before every cutoff) and ``campaign_table`` + ``campaign_desc`` +
``coupon_redempt`` (campaigns counted only if ``START_DAY < t0``, redemptions only if
``DAY < t0``).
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
        *,
        demographics: pd.DataFrame | None = None,
        campaign_table: pd.DataFrame | None = None,
        campaign_desc: pd.DataFrame | None = None,
        coupon_redempt: pd.DataFrame | None = None,
    ) -> None:
        """Validate inputs against ``config`` and precompute the shopping-day table.

        ``campaign_table``, ``campaign_desc`` and ``coupon_redempt`` must be passed together.
        """
        self.config = config
        sc = config.schema
        self._validate_inputs(baskets_df, household_day_df)
        self._demo = (
            None if demographics is None else self._encode_demographics(demographics)
        )
        campaign_inputs = (campaign_table, campaign_desc, coupon_redempt)
        if any(t is None for t in campaign_inputs) and any(
            t is not None for t in campaign_inputs
        ):
            raise PointInTimeFeatureError(
                "campaign_table, campaign_desc và coupon_redempt phải truyền cùng nhau"
            )
        self._campaigns: pd.DataFrame | None = None
        self._redemptions: pd.DataFrame | None = None
        if campaign_table is not None:
            self._campaigns, self._redemptions = self._prepare_campaigns(
                campaign_table, campaign_desc, coupon_redempt
            )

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
                n_coupon_baskets=(sc.used_coupon_col, "sum"),
                coupon_discount=(sc.coupon_discount_col, "sum"),
                **{sc.gap_col: (sc.gap_col, "first")},
            )
            .reset_index()
        )

    def _encode_demographics(self, demographics: pd.DataFrame) -> pd.DataFrame:
        """Static household attributes encoded once, indexed by household."""
        hs = self.config.household
        missing = [c for c in hs.demographic_required_columns if c not in demographics.columns]
        if missing:
            raise PointInTimeFeatureError(f"demographics thiếu cột bắt buộc: {missing}")
        demo = demographics[list(hs.demographic_required_columns)].copy()
        if demo[hs.household_col].duplicated().any():
            raise PointInTimeFeatureError("demographics bị trùng household")

        def text(col: str) -> pd.Series:
            return demo[col].astype("string").str.strip()

        encoded = pd.DataFrame(index=demo[hs.household_col].astype("int64").to_numpy())
        age_rank = {v: i + 1 for i, v in enumerate(hs.age_order)}
        income_rank = {v: i + 1 for i, v in enumerate(hs.income_order)}
        encoded["age_ord"] = text(hs.age_col).map(age_rank).astype("float64").to_numpy()
        encoded["income_ord"] = text(hs.income_col).map(income_rank).astype("float64").to_numpy()
        encoded["household_size"] = (
            text(hs.household_size_col).map(dict(hs.household_size_map)).astype("float64").to_numpy()
        )
        encoded["n_kids"] = text(hs.kid_col).map(dict(hs.kid_map)).astype("float64").to_numpy()
        for out_col, src_col, categories in (
            ("marital_status", hs.marital_col, hs.marital_categories),
            ("homeowner", hs.homeowner_col, hs.homeowner_categories),
            ("hh_comp", hs.hh_comp_col, hs.hh_comp_categories),
        ):
            encoded[out_col] = pd.Categorical(
                text(src_col).to_numpy(dtype=object), categories=list(categories)
            )
        return encoded

    def _prepare_campaigns(
        self,
        campaign_table: pd.DataFrame,
        campaign_desc: pd.DataFrame,
        coupon_redempt: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Household x campaign rows with start/end days, and household x redemption days."""
        hs = self.config.household
        checks = (
            ("campaign_table", campaign_table, hs.campaign_table_required_columns),
            ("campaign_desc", campaign_desc, hs.campaign_desc_required_columns),
            ("coupon_redempt", coupon_redempt, hs.coupon_redempt_required_columns),
        )
        for name, table, required in checks:
            missing = [c for c in required if c not in table.columns]
            if missing:
                raise PointInTimeFeatureError(f"{name} thiếu cột bắt buộc: {missing}")
        if campaign_desc[hs.campaign_col].duplicated().any():
            raise PointInTimeFeatureError("campaign_desc bị trùng CAMPAIGN")

        campaigns = (
            campaign_table[[hs.household_col, hs.campaign_col]]
            .drop_duplicates()
            .merge(
                campaign_desc[[hs.campaign_col, hs.start_day_col, hs.end_day_col]],
                on=hs.campaign_col,
                how="inner",
                validate="many_to_one",
            )
            .astype({hs.household_col: "int64"})
        )
        redemptions = (
            coupon_redempt[[hs.household_col, hs.redempt_day_col]]
            .dropna()
            .astype({hs.household_col: "int64", hs.redempt_day_col: "int64"})
            .reset_index(drop=True)
        )
        return campaigns, redemptions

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

        feats["spend_per_trip_c"] = spend / trips.where(trips > 0)

        self._add_cadence_features(feats, hist, n_days)
        self._add_temporal_dynamics_features(feats, hist)
        self._add_extended_features(feats, t0)
        self._add_flags(feats)
        blocks = [
            feats,
            self._window_features(feats, hist, t0),
            self._weekly_volatility_features(feats, hist, t0),
            self._coupon_features(feats, hist, t0),
        ]
        if self._demo is not None:
            blocks.append(self._household_features(feats.index))
        if self._campaigns is not None:
            blocks.append(self._campaign_features(feats.index, t0))
        feats = pd.concat(blocks, axis=1)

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
        non_empty = [f for f in frames if not f.empty]
        if not non_empty:
            return self._empty_frame()
        combined = pd.concat(non_empty, ignore_index=True)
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
        feats["overdue_days_c"] = feats["recency_c"] - feats["median_ipt_c"]

    def _window_features(
        self, feats: pd.DataFrame, hist: pd.DataFrame, t0: int
    ) -> pd.DataFrame:
        """Counts, rates, shares and raw ratios over look-back windows ``[t0 - W, t0 - 1]``."""
        sc = self.config.schema
        hh_col, day_col = sc.household_col, sc.day_col
        win = self.config.windows
        dpw = self.config.core.days_per_week

        hh = hist[hh_col].to_numpy()
        age = (t0 - hist[day_col]).to_numpy()
        n_baskets = hist["n_baskets"].to_numpy()
        day_spend = hist["day_spend"].to_numpy()
        coupon_baskets = hist["n_coupon_baskets"].to_numpy()
        coupon_discount = hist["coupon_discount"].to_numpy()

        indicator: dict[str, np.ndarray] = {}
        for w in win.day_windows:
            inside = age <= w
            indicator[f"baskets_{w}"] = np.where(inside, n_baskets, 0)
            indicator[f"days_{w}"] = inside.astype("int64")
            indicator[f"spend_{w}"] = np.where(inside, day_spend, 0.0)
            indicator[f"coupon_baskets_{w}"] = np.where(inside, coupon_baskets, 0)
            indicator[f"coupon_discount_{w}"] = np.where(inside, coupon_discount, 0.0)
        sums = pd.DataFrame(indicator).groupby(hh).sum()
        total = pd.Series(n_baskets).groupby(hh).sum()

        # Distinct 7-day buckets (counted back from t0) with a purchase inside the window.
        buckets = (
            pd.DataFrame({"hh": hh, "bucket": (age - 1) // dpw, "age": age})
            .groupby(["hh", "bucket"])["age"]
            .min()
            .reset_index()
        )
        active = pd.DataFrame(
            {w: (buckets["age"].to_numpy() <= w).astype("int64") for w in win.day_windows}
        ).groupby(buckets["hh"].to_numpy()).sum()

        # Department counted in the window if its last purchase before t0 falls inside it.
        hd = self._hdays.loc[self._hdays[day_col] < t0]
        last_dept = hd.groupby([hh_col, sc.department_col])[day_col].max().reset_index()
        dept_age = t0 - last_dept[day_col].to_numpy()
        depts = pd.DataFrame(
            {w: (dept_age <= w).astype("int64") for w in win.day_windows}
        ).groupby(last_dept[hh_col].to_numpy()).sum()

        tenure = feats["tenure_c"]
        out: dict[str, pd.Series] = {}
        out["n_baskets_total_c"] = total
        for w in win.day_windows:
            n_w = sums[f"baskets_{w}"]
            spend_w = sums[f"spend_{w}"]
            out[f"n_baskets_{w}d_c"] = n_w
            out[f"basket_rate_{w}d_c"] = n_w / np.minimum(w, tenure)
            out[f"basket_share_{w}d_c"] = n_w / total
            out[f"n_days_{w}d_c"] = sums[f"days_{w}"]
            out[f"spend_{w}d_c"] = spend_w
            out[f"spend_per_basket_{w}d_c"] = spend_w / n_w.where(n_w > 0)
            out[f"active_weeks_{w}d_c"] = active[w]
            out[f"n_depts_{w}d_c"] = depts[w]
            coupon_w = sums[f"coupon_baskets_{w}"]
            out[f"n_coupon_baskets_{w}d_c"] = coupon_w
            out[f"coupon_basket_share_{w}d_c"] = coupon_w / n_w.where(n_w > 0)
            out[f"coupon_discount_share_{w}d_c"] = (
                sums[f"coupon_discount_{w}"] / spend_w.where(spend_w > 0)
            )

        for a, b in win.ratio_pairs:
            for metric, prefix in (("baskets", "basket"), ("spend", "spend"), ("days", "days")):
                num = sums[f"{metric}_{a}"]
                den = sums[f"{metric}_{b}"]
                out[f"{prefix}_ratio_{a}_{b}_c"] = num / den.where(den > 0)
        return pd.DataFrame(out, index=feats.index)

    def _weekly_volatility_features(
        self, feats: pd.DataFrame, hist: pd.DataFrame, t0: int
    ) -> pd.DataFrame:
        """Std, CV, coverage and longest inactive run of purchase days per 7-day week."""
        sc = self.config.schema
        hh_col, day_col = sc.household_col, sc.day_col
        win = self.config.windows
        dpw = self.config.core.days_per_week

        age = t0 - hist[day_col]
        buckets = (
            pd.DataFrame(
                {"hh": hist[hh_col].to_numpy(), "bucket": ((age - 1) // dpw).to_numpy()}
            )
            .groupby(["hh", "bucket"])
            .size()
            .rename("n_days")
            .reset_index()
        )
        full_weeks = feats["tenure_c"] // dpw
        limits = [(f"_{n}w", full_weeks.clip(upper=n)) for n in win.week_windows]
        limits.append(("", full_weeks))
        out: dict[str, pd.Series] = {}

        for suffix, k in limits:
            sub = buckets.loc[buckets["bucket"] < buckets["hh"].map(k)]
            key = sub["hh"]
            total_days = sub["n_days"].groupby(key).sum().reindex(k.index, fill_value=0)
            sq_days = (sub["n_days"] ** 2).groupby(key).sum().reindex(k.index, fill_value=0)
            n_active = key.value_counts().reindex(k.index, fill_value=0)

            k_float = k.astype("float64").where(k > 0)
            mean = total_days / k_float
            var = (sq_days - k_float * mean**2) / (k_float - 1)
            std = np.sqrt(var.clip(lower=0)).where(k >= win.min_weeks_for_volatility)

            out[f"weekly_frequency_std{suffix}_c"] = std
            out[f"weekly_frequency_cv{suffix}_c"] = std / mean.where(mean > 0)
            out[f"weekly_coverage{suffix}_c"] = n_active / k_float

            # Longest run of consecutive weeks without purchase inside the window.
            prev = sub.groupby("hh")["bucket"].shift()
            run = (sub["bucket"] - prev - 1).fillna(sub["bucket"])
            inner = run.groupby(key).max().reindex(k.index)
            trailing = k - 1 - sub["bucket"].groupby(key).max().reindex(k.index)
            longest = pd.concat([inner, trailing], axis=1).max(axis=1)
            longest = longest.where(n_active > 0, k.astype("float64"))
            out[f"max_inactive_weeks{suffix}_c"] = longest.where(k > 0)
        return pd.DataFrame(out, index=feats.index)

    def _coupon_features(
        self, feats: pd.DataFrame, hist: pd.DataFrame, t0: int
    ) -> pd.DataFrame:
        """All-history coupon use: flag, counts, recency and discount / spend."""
        sc = self.config.schema
        hh_col, day_col = sc.household_col, sc.day_col
        dtype = self.config.flags.flag_dtype

        g = hist.groupby(hh_col, sort=True)
        n_coupon = g["n_coupon_baskets"].sum()
        discount = g["coupon_discount"].sum()
        spend = g["day_spend"].sum()
        last_coupon_day = hist.loc[hist["n_coupon_baskets"] > 0].groupby(hh_col)[day_col].max()

        out: dict[str, pd.Series] = {
            "used_coupon_ever_c": (n_coupon > 0).astype(dtype),
            "n_coupon_baskets_c": n_coupon,
            "days_since_last_coupon_c": t0 - last_coupon_day,
            "coupon_discount_c": discount,
            "coupon_discount_share_c": discount / spend.where(spend > 0),
        }
        return pd.DataFrame(out, index=feats.index)

    def _household_features(self, index: pd.Index) -> pd.DataFrame:
        """Static demographic attributes; NaN for households without a demographic record."""
        dtype = self.config.flags.flag_dtype
        demo = self._demo.reindex(index)
        demo.insert(0, "has_demographic", index.isin(self._demo.index).astype(dtype))
        return demo

    def _campaign_features(self, index: pd.Index, t0: int) -> pd.DataFrame:
        """Campaigns started before ``t0`` and coupon redemptions with ``DAY < t0``."""
        hs = self.config.household
        hh_col = hs.household_col
        dtype = self.config.flags.flag_dtype

        camp = self._campaigns.loc[self._campaigns[hs.start_day_col] < t0]
        n_campaigns = camp.groupby(hh_col).size().reindex(index, fill_value=0)
        active = (
            camp.loc[camp[hs.end_day_col] >= t0]
            .groupby(hh_col)
            .size()
            .reindex(index, fill_value=0)
        )
        red = self._redemptions.loc[self._redemptions[hs.redempt_day_col] < t0]
        rg = red.groupby(hh_col)
        n_red = rg.size().reindex(index, fill_value=0)
        last_red = rg[hs.redempt_day_col].max().reindex(index)

        out: dict[str, pd.Series] = {
            "n_campaigns_received_c": n_campaigns,
            "in_active_campaign_c": (active > 0).astype(dtype),
            "n_redemptions_c": n_red,
            "days_since_last_redemption_c": t0 - last_red,
            "redemption_per_campaign_c": n_red / n_campaigns.where(n_campaigns > 0),
        }
        return pd.DataFrame(out, index=index)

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
        return [c for c in self.config.output_columns if c in present_set]

    def _empty_frame(self) -> pd.DataFrame:
        cols = list(self.config.output_columns)
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols})[
            self._present_output_columns()
        ]

    def _present_output_columns(self) -> list[str]:
        """Output columns this extractor can produce given the optional tables it received."""
        cols_cfg = self.config.columns
        skip: set[str] = set()
        if self._demo is None:
            skip |= set(cols_cfg.household_columns)
        if self._campaigns is None:
            skip |= set(cols_cfg.campaign_columns)
        return [c for c in self.config.output_columns if c not in skip]
