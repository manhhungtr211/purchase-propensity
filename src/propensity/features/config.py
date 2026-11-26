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
        "weekly_coverage_c",
        "spend_per_trip_c",
        "median_ipt_c",
        "cv_ipt_c",
        "cv_drop_max_c",
        "robust_cv_c",
        "lapse_ratio_c",
    )
    trend_columns: tuple[str, ...] = ("recent_ipt_ratio_c",)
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
            + self.flag_columns
        )

    @property
    def empty_frame_columns(self) -> tuple[str, ...]:
        """Columns returned when no household has history before cutoff."""
        return self.all_ordered_columns


@dataclass(frozen=True, slots=True)
class CoreWindowConfig:
    """Cluster 3: Calendar scaling and bounds for core frequency & coverage."""

    days_per_week: int = 7
    max_weekly_coverage: float = 1.0

    def __post_init__(self) -> None:
        if self.days_per_week <= 0:
            raise FeatureConfigError("days_per_week phải > 0")
        if not (0.0 < self.max_weekly_coverage <= 1.0):
            raise FeatureConfigError("max_weekly_coverage phải nằm trong (0, 1]")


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
    flags: FlagConfig = field(default_factory=FlagConfig)
    time: TimeConfig = time_config

    def __post_init__(self) -> None:
        if self.columns.key_columns[0] != self.schema.household_col:
            raise FeatureConfigError(
                f"Cột khóa đầu tiên trong columns.key_columns ({self.columns.key_columns[0]!r}) "
                f"phải khớp với schema.household_col ({self.schema.household_col!r})"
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
