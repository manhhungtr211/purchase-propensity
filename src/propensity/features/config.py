"""Centralized configuration for point-in-time household feature extraction.

Organizes input table schemas (``baskets_df`` / ``household_day_df`` produced by
``propensity.io.loader``), output feature groups, time/cutoff rules, and
statistical/behavioral calculation thresholds into immutable config clusters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from propensity.time_config import TimeConfig, time_config


class FeatureConfigError(ValueError):
    """Raised when point-in-time feature configuration parameters are invalid."""


@dataclass(frozen=True, slots=True)
class InputSchemaConfig:
    """Cluster 1: Column names of the two pre-joined input tables."""

    household_col: str = "household_key"
    basket_col: str = "BASKET_ID"
    day_col: str = "DAY"
    store_col: str = "STORE_ID"
    department_col: str = "DEPARTMENT"
    gap_col: str = "inter_shopping_day_gap"
    basket_spend_col: str = "basket_spend"
    basket_items_col: str = "basket_items"
    n_departments_col: str = "n_departments"
    has_perishable_col: str = "has_perishable"
    perishable_spend_col: str = "perishable_spend"
    private_spend_col: str = "private_spend"
    is_gas_only_col: str = "is_gas_only"
    used_coupon_col: str = "used_coupon"
    coupon_discount_col: str = "coupon_discount"
    min_valid_basket_spend: float = 0.0

    def __post_init__(self) -> None:
        cols = self._all_columns()
        if any(not isinstance(c, str) or not c.strip() for c in cols):
            raise FeatureConfigError("Tên cột đầu vào không được rỗng")
        if len(set(cols)) != len(cols):
            raise FeatureConfigError("Tên các cột đầu vào không được trùng nhau")
        if self.min_valid_basket_spend < 0:
            raise FeatureConfigError("min_valid_basket_spend phải >= 0")

    def _all_columns(self) -> tuple[str, ...]:
        return (
            self.household_col,
            self.basket_col,
            self.day_col,
            self.store_col,
            self.department_col,
            self.gap_col,
            self.basket_spend_col,
            self.basket_items_col,
            self.n_departments_col,
            self.has_perishable_col,
            self.perishable_spend_col,
            self.private_spend_col,
            self.is_gas_only_col,
            self.used_coupon_col,
            self.coupon_discount_col,
        )

    @property
    def baskets_required_columns(self) -> tuple[str, ...]:
        """Columns required on ``baskets_df`` (one row per basket)."""
        return (
            self.household_col,
            self.basket_col,
            self.day_col,
            self.store_col,
            self.gap_col,
            self.basket_spend_col,
            self.basket_items_col,
            self.n_departments_col,
            self.has_perishable_col,
            self.perishable_spend_col,
            self.private_spend_col,
            self.is_gas_only_col,
            self.used_coupon_col,
            self.coupon_discount_col,
        )

    @property
    def household_day_required_columns(self) -> tuple[str, ...]:
        """Columns required on ``household_day_df`` (household x day x department)."""
        return (self.household_col, self.day_col, self.department_col)


@dataclass(frozen=True, slots=True)
class OutputColumnsConfig:
    """Cluster 2: Output panel key and feature column groups in canonical order."""

    key_columns: tuple[str, ...] = ("household_key", "cutoff_day")
    core_columns: tuple[str, ...] = (
        "recency_c",
        "tenure_c",
        "n_purchase_days_c",
        "F_c",
        "spend_per_trip_c",
        "median_ipt_c",
        "cv_ipt_c",
        "cv_drop_max_c",
        "robust_cv_c",
        "lapse_ratio_c",
    )
    trend_columns: tuple[str, ...] = ("recent_ipt_ratio_c", "overdue_days_c")
    extended_columns: tuple[str, ...] = (
        "median_basket_spend_c",
        "median_basket_items_c",
        "mean_basket_departments_c",
        "last_basket_ratio_c",
        "perishable_basket_share_c",
        "perishable_spend_share_c",
        "private_spend_share_c",
        "gas_only_basket_share_c",
        "coupon_basket_share_c",
        "n_stores_c",
        "n_departments_c",
        "dept_entropy_c",
    )
    coupon_columns: tuple[str, ...] = (
        "used_coupon_ever_c",
        "n_coupon_baskets_c",
        "days_since_last_coupon_c",
        "coupon_discount_c",
        "coupon_discount_share_c",
    )
    household_columns: tuple[str, ...] = (
        "has_demographic",
        "age_ord",
        "income_ord",
        "household_size",
        "n_kids",
        "marital_status",
        "homeowner",
        "hh_comp",
    )
    campaign_columns: tuple[str, ...] = (
        "n_campaigns_received_c",
        "in_active_campaign_c",
        "n_redemptions_c",
        "days_since_last_redemption_c",
        "redemption_per_campaign_c",
    )
    flag_columns: tuple[str, ...] = (
        "flag_short_history",
        "flag_no_ipt",
        "flag_no_cv",
        "flag_no_trend",
    )

    def __post_init__(self) -> None:
        if len(self.key_columns) != 2:
            raise FeatureConfigError(
                "key_columns phải gồm đúng 2 cột (household_col, cutoff_col)"
            )
        groups = (
            self.key_columns,
            self.core_columns,
            self.trend_columns,
            self.extended_columns,
            self.coupon_columns,
            self.household_columns,
            self.campaign_columns,
            self.flag_columns,
        )
        if any(len(g) == 0 for g in groups):
            raise FeatureConfigError("Các nhóm cột đầu ra không được rỗng")
        all_cols = self.all_ordered_columns
        if any(not isinstance(c, str) or not c.strip() for c in all_cols):
            raise FeatureConfigError("Tên cột đầu ra không được rỗng")
        if len(set(all_cols)) != len(all_cols):
            raise FeatureConfigError("Tên các cột đầu ra bị trùng giữa các nhóm")

    @property
    def cutoff_col(self) -> str:
        """Name of the temporal cutoff column in the output panel."""
        return self.key_columns[1]

    @property
    def all_ordered_columns(self) -> tuple[str, ...]:
        """Full canonical ordering across all output column families."""
        return (
            self.key_columns
            + self.core_columns
            + self.trend_columns
            + self.extended_columns
            + self.coupon_columns
            + self.household_columns
            + self.campaign_columns
            + self.flag_columns
        )

    @property
    def empty_frame_columns(self) -> tuple[str, ...]:
        """Columns returned when no household has history before cutoff."""
        return self.all_ordered_columns


@dataclass(frozen=True, slots=True)
class CoreWindowConfig:
    """Cluster 3: Calendar scaling for core frequency and weekly buckets."""

    days_per_week: int = 7

    def __post_init__(self) -> None:
        if self.days_per_week <= 0:
            raise FeatureConfigError("days_per_week phải > 0")


@dataclass(frozen=True, slots=True)
class CadenceConfig:
    """Cluster 4: Minimum sample rules and quantiles for IPT cadence & regularity."""

    min_days_for_cv: int = 3
    min_gaps_for_cv_drop_max: int = 3
    iqr_lower_quantile: float = 0.25
    iqr_upper_quantile: float = 0.75

    def __post_init__(self) -> None:
        if self.min_days_for_cv < 3:
            raise FeatureConfigError(
                "min_days_for_cv phải >= 3 (cần tối thiểu 2 khoảng cách để tính độ lệch chuẩn mẫu)"
            )
        if self.min_gaps_for_cv_drop_max < 3:
            raise FeatureConfigError(
                "min_gaps_for_cv_drop_max phải >= 3 (cần còn >= 2 khoảng cách sau khi bỏ max gap)"
            )
        if not (0.0 <= self.iqr_lower_quantile < self.iqr_upper_quantile <= 1.0):
            raise FeatureConfigError(
                "Quantile cho IQR phải thỏa 0.0 <= iqr_lower_quantile < iqr_upper_quantile <= 1.0"
            )


@dataclass(frozen=True, slots=True)
class TrendConfig:
    """Cluster 5: Window sizes for recent IPT acceleration / slowdown detection."""

    recent_gaps: int = 3
    min_gaps_for_trend: int = 8

    def __post_init__(self) -> None:
        if self.recent_gaps < 1:
            raise FeatureConfigError("recent_gaps phải >= 1")
        if self.min_gaps_for_trend <= self.recent_gaps:
            raise FeatureConfigError(
                "min_gaps_for_trend phải lớn hơn recent_gaps để còn dữ liệu nền phía trước"
            )


@dataclass(frozen=True, slots=True)
class ExtendedFeatureConfig:
    """Cluster 6: Thresholds for basket-level and department-mix features."""

    min_baskets_for_last_basket_ratio: int = 3
    entropy_log_base: float = 2.0

    def __post_init__(self) -> None:
        if self.min_baskets_for_last_basket_ratio < 2:
            raise FeatureConfigError(
                "min_baskets_for_last_basket_ratio phải >= 2 (cần ít nhất 1 basket trước đó làm mốc so sánh)"
            )
        if self.entropy_log_base <= 0 or self.entropy_log_base == 1:
            raise FeatureConfigError("entropy_log_base phải > 0 và khác 1")


@dataclass(frozen=True, slots=True)
class WindowConfig:
    """Cluster 6b: Look-back windows, window ratios and weekly volatility windows.

    Day windows cover ``[t0 - W, t0 - 1]``. Weekly buckets are 7-day blocks counted back
    from the cutoff (week 1 = ``t0-7 .. t0-1``); a window of ``N`` weeks uses
    ``min(N, floor(tenure / 7))`` full weeks, and the all-history version uses
    ``floor(tenure / 7)``.
    """

    day_windows: tuple[int, ...] = (7, 14, 30, 60, 90, 120, 150, 180)
    ratio_pairs: tuple[tuple[int, int], ...] = (
        (7, 30),
        (7, 60),
        (14, 30),
        (14, 60),
        (14, 90),
        (14, 120),
        (30, 150),
        (30, 180),
    )
    week_windows: tuple[int, ...] = (4, 8, 12, 16)
    min_weeks_for_volatility: int = 4

    def __post_init__(self) -> None:
        for name, values in (("day_windows", self.day_windows), ("week_windows", self.week_windows)):
            if not values or any(v <= 0 for v in values):
                raise FeatureConfigError(f"{name} phải khác rỗng và gồm số > 0")
            if len(set(values)) != len(values):
                raise FeatureConfigError(f"{name} có giá trị trùng")
        for a, b in self.ratio_pairs:
            if a not in self.day_windows or b not in self.day_windows:
                raise FeatureConfigError(f"Cặp tỷ lệ ({a}, {b}) phải thuộc day_windows")
            if a >= b:
                raise FeatureConfigError(f"Cặp tỷ lệ ({a}, {b}) cần tử số < mẫu số")
        if len(set(self.ratio_pairs)) != len(self.ratio_pairs):
            raise FeatureConfigError("ratio_pairs có cặp trùng")
        if self.min_weeks_for_volatility < 2:
            raise FeatureConfigError("min_weeks_for_volatility phải >= 2")

    @property
    def week_suffixes(self) -> tuple[str, ...]:
        """Column suffixes for weekly features: one per week window, then all history."""
        return tuple(f"_{n}w" for n in self.week_windows) + ("",)

    @property
    def output_columns(self) -> tuple[str, ...]:
        """Window feature columns in canonical order."""
        w = self.day_windows
        pairs = self.ratio_pairs
        cols: list[str] = []
        cols += [f"n_baskets_{d}d_c" for d in w]
        cols += [f"basket_rate_{d}d_c" for d in w]
        cols += [f"basket_ratio_{a}_{b}_c" for a, b in pairs]
        cols += ["n_baskets_total_c"]
        cols += [f"basket_share_{d}d_c" for d in w]
        cols += [f"n_days_{d}d_c" for d in w]
        cols += [f"spend_{d}d_c" for d in w]
        cols += [f"spend_per_basket_{d}d_c" for d in w]
        cols += [f"active_weeks_{d}d_c" for d in w]
        cols += [f"n_depts_{d}d_c" for d in w]
        cols += [f"n_coupon_baskets_{d}d_c" for d in w]
        cols += [f"coupon_basket_share_{d}d_c" for d in w]
        cols += [f"coupon_discount_share_{d}d_c" for d in w]
        cols += [f"spend_ratio_{a}_{b}_c" for a, b in pairs]
        cols += [f"days_ratio_{a}_{b}_c" for a, b in pairs]
        for metric in (
            "weekly_frequency_std",
            "weekly_frequency_cv",
            "weekly_coverage",
            "max_inactive_weeks",
        ):
            cols += [f"{metric}{s}_c" for s in self.week_suffixes]
        return tuple(cols)


@dataclass(frozen=True, slots=True)
class HouseholdSourceConfig:
    """Cluster 6c: Raw demographic / campaign / redemption columns and encodings.

    Demographics are static attributes (no date) and are assumed known before every
    cutoff. Ordinal maps turn ordered text bands into numbers; nominal attributes are
    pandas ``category`` columns with fixed categories so codes match across cutoffs.
    """

    household_col: str = "household_key"
    age_col: str = "AGE_DESC"
    income_col: str = "INCOME_DESC"
    household_size_col: str = "HOUSEHOLD_SIZE_DESC"
    kid_col: str = "KID_CATEGORY_DESC"
    marital_col: str = "MARITAL_STATUS_CODE"
    homeowner_col: str = "HOMEOWNER_DESC"
    hh_comp_col: str = "HH_COMP_DESC"
    campaign_col: str = "CAMPAIGN"
    start_day_col: str = "START_DAY"
    end_day_col: str = "END_DAY"
    redempt_day_col: str = "DAY"

    age_order: tuple[str, ...] = ("19-24", "25-34", "35-44", "45-54", "55-64", "65+")
    income_order: tuple[str, ...] = (
        "Under 15K",
        "15-24K",
        "25-34K",
        "35-49K",
        "50-74K",
        "75-99K",
        "100-124K",
        "125-149K",
        "150-174K",
        "175-199K",
        "200-249K",
        "250K+",
    )
    household_size_map: tuple[tuple[str, int], ...] = (
        ("1", 1),
        ("2", 2),
        ("3", 3),
        ("4", 4),
        ("5+", 5),
    )
    kid_map: tuple[tuple[str, int], ...] = (
        ("None/Unknown", 0),
        ("1", 1),
        ("2", 2),
        ("3+", 3),
    )
    marital_categories: tuple[str, ...] = ("A", "B", "U")
    homeowner_categories: tuple[str, ...] = (
        "Homeowner",
        "Probable Owner",
        "Renter",
        "Probable Renter",
        "Unknown",
    )
    hh_comp_categories: tuple[str, ...] = (
        "1 Adult Kids",
        "2 Adults Kids",
        "2 Adults No Kids",
        "Single Female",
        "Single Male",
        "Unknown",
    )

    def __post_init__(self) -> None:
        for name in (
            "age_order",
            "income_order",
            "marital_categories",
            "homeowner_categories",
            "hh_comp_categories",
        ):
            values = getattr(self, name)
            if not values or len(set(values)) != len(values):
                raise FeatureConfigError(f"{name} phải khác rỗng và không trùng")
        for name in ("household_size_map", "kid_map"):
            keys = [k for k, _ in getattr(self, name)]
            if not keys or len(set(keys)) != len(keys):
                raise FeatureConfigError(f"{name} phải khác rỗng và không trùng khóa")

    @property
    def demographic_required_columns(self) -> tuple[str, ...]:
        """Columns required on the raw ``hh_demographic`` table."""
        return (
            self.household_col,
            self.age_col,
            self.income_col,
            self.household_size_col,
            self.kid_col,
            self.marital_col,
            self.homeowner_col,
            self.hh_comp_col,
        )

    @property
    def campaign_table_required_columns(self) -> tuple[str, ...]:
        """Columns required on ``campaign_table`` (household x campaign)."""
        return (self.household_col, self.campaign_col)

    @property
    def campaign_desc_required_columns(self) -> tuple[str, ...]:
        """Columns required on ``campaign_desc`` (campaign dates)."""
        return (self.campaign_col, self.start_day_col, self.end_day_col)

    @property
    def coupon_redempt_required_columns(self) -> tuple[str, ...]:
        """Columns required on ``coupon_redempt`` (household x redemption day)."""
        return (self.household_col, self.redempt_day_col)


@dataclass(frozen=True, slots=True)
class FlagConfig:
    """Cluster 7: Thresholds and dtypes for short-history & structural-null flags."""

    short_history_days: int = 28
    flag_dtype: str = "uint8"

    def __post_init__(self) -> None:
        if self.short_history_days <= 0:
            raise FeatureConfigError("short_history_days phải > 0")
        if not isinstance(self.flag_dtype, str) or not self.flag_dtype.strip():
            raise FeatureConfigError("flag_dtype không hợp lệ")


@dataclass(frozen=True, slots=True)
class LabelInputSchemaConfig:
    """Cluster 8: Required columns and validation bounds on ``baskets_df`` for labels."""

    household_col: str = "household_key"
    basket_col: str = "BASKET_ID"
    day_col: str = "DAY"
    basket_spend_col: str = "basket_spend"
    min_valid_basket_spend: float = 0.0

    def __post_init__(self) -> None:
        cols = self.required_columns
        if any(not isinstance(c, str) or not c.strip() for c in cols):
            raise FeatureConfigError("Tên cột đầu vào của bảng tạo nhãn không được rỗng")
        if len(set(cols)) != len(cols):
            raise FeatureConfigError("Tên các cột đầu vào của bảng tạo nhãn không được trùng")
        if self.min_valid_basket_spend < 0:
            raise FeatureConfigError("min_valid_basket_spend phải >= 0")

    @property
    def required_columns(self) -> tuple[str, ...]:
        """Columns required on ``baskets_df`` for label extraction."""
        return (
            self.household_col,
            self.basket_col,
            self.day_col,
            self.basket_spend_col,
        )


@dataclass(frozen=True, slots=True)
class LabelOutputConfig:
    """Cluster 9: Output panel key and binary target column configuration."""

    key_columns: tuple[str, ...] = ("household_key", "cutoff_day")
    target_col: str = "target"
    target_dtype: str = "int64"

    def __post_init__(self) -> None:
        if len(self.key_columns) != 2:
            raise FeatureConfigError(
                "key_columns của bảng nhãn phải gồm đúng 2 cột (household_col, cutoff_col)"
            )
        all_cols = self.all_ordered_columns
        if any(not isinstance(c, str) or not c.strip() for c in all_cols):
            raise FeatureConfigError("Tên cột đầu ra của bảng nhãn không được rỗng")
        if len(set(all_cols)) != len(all_cols):
            raise FeatureConfigError("Tên cột đầu ra của bảng nhãn bị trùng")
        if not isinstance(self.target_dtype, str) or not self.target_dtype.strip():
            raise FeatureConfigError("target_dtype không hợp lệ")

    @property
    def cutoff_col(self) -> str:
        """Name of the temporal cutoff column in the output label panel."""
        return self.key_columns[1]

    @property
    def all_ordered_columns(self) -> tuple[str, ...]:
        """Canonical column ordering: ``(household_key, cutoff_day, target)``."""
        return (*self.key_columns, self.target_col)


@dataclass(frozen=True, slots=True)
class PointInTimeFeatureConfig:
    """Master configuration aggregating all point-in-time feature config clusters."""

    schema: InputSchemaConfig = field(default_factory=InputSchemaConfig)
    columns: OutputColumnsConfig = field(default_factory=OutputColumnsConfig)
    core: CoreWindowConfig = field(default_factory=CoreWindowConfig)
    cadence: CadenceConfig = field(default_factory=CadenceConfig)
    trend: TrendConfig = field(default_factory=TrendConfig)
    extended: ExtendedFeatureConfig = field(default_factory=ExtendedFeatureConfig)
    windows: WindowConfig = field(default_factory=WindowConfig)
    household: HouseholdSourceConfig = field(default_factory=HouseholdSourceConfig)
    flags: FlagConfig = field(default_factory=FlagConfig)
    time: TimeConfig = time_config

    def __post_init__(self) -> None:
        if self.columns.key_columns[0] != self.schema.household_col:
            raise FeatureConfigError(
                f"Cột khóa đầu tiên trong columns.key_columns ({self.columns.key_columns[0]!r}) "
                f"phải khớp với schema.household_col ({self.schema.household_col!r})"
            )
        cols = self.output_columns
        if len(set(cols)) != len(cols):
            raise FeatureConfigError("Tên cột đầu ra bị trùng giữa các nhóm cố định và nhóm cửa sổ")

    @property
    def output_columns(self) -> tuple[str, ...]:
        """Full output ordering: keys, core, trend, window, extended, coupon, household,
        campaign, flags."""
        c = self.columns
        return (
            c.key_columns
            + c.core_columns
            + c.trend_columns
            + self.windows.output_columns
            + c.extended_columns
            + c.coupon_columns
            + c.household_columns
            + c.campaign_columns
            + c.flag_columns
        )


@dataclass(frozen=True, slots=True)
class PointInTimeLabelConfig:
    """Master configuration for point-in-time binary purchase label generation."""

    schema: LabelInputSchemaConfig = field(default_factory=LabelInputSchemaConfig)
    columns: LabelOutputConfig = field(default_factory=LabelOutputConfig)
    time: TimeConfig = time_config
    enforce_complete_window: bool = True

    def __post_init__(self) -> None:
        if self.columns.key_columns[0] != self.schema.household_col:
            raise FeatureConfigError(
                f"Cột khóa đầu tiên trong columns.key_columns ({self.columns.key_columns[0]!r}) "
                f"phải khớp với schema.household_col ({self.schema.household_col!r})"
            )


feature_config: Final = PointInTimeFeatureConfig()
label_config: Final = PointInTimeLabelConfig()
