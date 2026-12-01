"""Configuration for the training pipeline (dataset assembly and temporal split).

Other clusters (preprocessing, model, evaluation) are added here as their modules
are written.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from propensity.config.time import TimeConfig, time_config


class ModelingConfigError(ValueError):
    """Raised when modeling configuration parameters are invalid."""


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Column names and temporal split boundaries.

    A row belongs to ``train`` if ``cutoff_day <= train_end_cutoff``, to ``val`` if
    ``train_end_cutoff < cutoff_day <= val_end_cutoff``, otherwise to ``test``.
    The boundaries are working defaults (not yet locked by the user).
    """

    household_col: str = "household_key"
    cutoff_col: str = "cutoff_day"
    target_col: str = "target"
    split_col: str = "split"
    train_name: str = "train"
    val_name: str = "val"
    test_name: str = "test"
    train_end_cutoff: int = 532
    val_end_cutoff: int = 616
    time: TimeConfig = time_config

    def __post_init__(self) -> None:
        names = (
            self.household_col,
            self.cutoff_col,
            self.target_col,
            self.split_col,
            self.train_name,
            self.val_name,
            self.test_name,
        )
        if any(not isinstance(n, str) or not n.strip() for n in names):
            raise ModelingConfigError("Tên cột và tên split không được rỗng")
        if len({self.household_col, self.cutoff_col, self.target_col, self.split_col}) != 4:
            raise ModelingConfigError("Tên các cột khóa/nhãn/split không được trùng nhau")
        if len({self.train_name, self.val_name, self.test_name}) != 3:
            raise ModelingConfigError("Tên ba split không được trùng nhau")

        grid = self.time.cutoffs
        if self.train_end_cutoff not in grid or self.val_end_cutoff not in grid:
            raise ModelingConfigError("train_end_cutoff và val_end_cutoff phải thuộc lưới cutoff")
        if not self.train_end_cutoff < self.val_end_cutoff < grid[-1]:
            raise ModelingConfigError(
                "Cần train_end_cutoff < val_end_cutoff < cutoff cuối cùng của lưới"
            )

        horizon = self.time.prediction_window_days
        for boundary in (self.train_end_cutoff, self.val_end_cutoff):
            next_cutoff = next(c for c in grid if c > boundary)
            if boundary + horizon > next_cutoff:
                raise ModelingConfigError(
                    f"Cửa sổ nhãn của cutoff {boundary} chồng sang cutoff {next_cutoff} "
                    "của split kế tiếp"
                )

    @property
    def split_names(self) -> tuple[str, str, str]:
        """Split names in chronological order."""
        return (self.train_name, self.val_name, self.test_name)


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    """Which columns form the model matrix ``X``.

    ``feature_columns=None`` means every column except ``exclude_columns``.
    Thresholds for ``fit_preprocessor`` are added when that function is written.
    """

    exclude_columns: tuple[str, ...] = ("household_key", "cutoff_day", "target", "split")
    feature_columns: tuple[str, ...] | None = None
    target_col: str = "target"

    def __post_init__(self) -> None:
        if not isinstance(self.target_col, str) or not self.target_col.strip():
            raise ModelingConfigError("target_col không được rỗng")
        if any(not isinstance(c, str) or not c.strip() for c in self.exclude_columns):
            raise ModelingConfigError("Tên cột trong exclude_columns không được rỗng")
        if self.feature_columns is None:
            return
        if not self.feature_columns:
            raise ModelingConfigError("feature_columns không được rỗng (dùng None để lấy tất cả)")
        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ModelingConfigError("feature_columns có tên cột bị trùng")
        overlap = set(self.feature_columns) & (set(self.exclude_columns) | {self.target_col})
        if overlap:
            raise ModelingConfigError(
                f"feature_columns trùng với exclude_columns: {sorted(overlap)}"
            )


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """LightGBM hyperparameters with early stopping on the validation split."""

    n_estimators: int = 2000
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 100
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 50
    eval_metric: str = "binary_logloss"
    random_state: int = 42
    n_jobs: int = 1

    def __post_init__(self) -> None:
        if self.n_estimators < 1 or self.early_stopping_rounds < 1:
            raise ModelingConfigError("n_estimators và early_stopping_rounds phải >= 1")
        if not 0.0 < self.learning_rate <= 1.0:
            raise ModelingConfigError("learning_rate phải nằm trong (0, 1]")
        if self.num_leaves < 2 or self.min_child_samples < 1:
            raise ModelingConfigError("num_leaves phải >= 2 và min_child_samples phải >= 1")
        if not 0.0 < self.subsample <= 1.0 or not 0.0 < self.colsample_bytree <= 1.0:
            raise ModelingConfigError("subsample và colsample_bytree phải nằm trong (0, 1]")
        if self.reg_lambda < 0:
            raise ModelingConfigError("reg_lambda phải >= 0")
        if not isinstance(self.eval_metric, str) or not self.eval_metric.strip():
            raise ModelingConfigError("eval_metric không được rỗng")


@dataclass(frozen=True, slots=True)
class XGBoostConfig:
    """XGBoost hyperparameters with early stopping on the validation split."""

    n_estimators: int = 2000
    learning_rate: float = 0.05
    max_depth: int = 6
    min_child_weight: float = 5.0
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 50
    eval_metric: str = "logloss"
    random_state: int = 42
    n_jobs: int = 1

    def __post_init__(self) -> None:
        if self.n_estimators < 1 or self.early_stopping_rounds < 1:
            raise ModelingConfigError("n_estimators và early_stopping_rounds phải >= 1")
        if not 0.0 < self.learning_rate <= 1.0:
            raise ModelingConfigError("learning_rate phải nằm trong (0, 1]")
        if self.max_depth < 1 or self.min_child_weight < 0:
            raise ModelingConfigError("max_depth phải >= 1 và min_child_weight phải >= 0")
        if not 0.0 < self.subsample <= 1.0 or not 0.0 < self.colsample_bytree <= 1.0:
            raise ModelingConfigError("subsample và colsample_bytree phải nằm trong (0, 1]")
        if self.reg_lambda < 0:
            raise ModelingConfigError("reg_lambda phải >= 0")
        if not isinstance(self.eval_metric, str) or not self.eval_metric.strip():
            raise ModelingConfigError("eval_metric không được rỗng")


@dataclass(frozen=True, slots=True)
class CatBoostConfig:
    """CatBoost hyperparameters with early stopping on the validation split."""

    iterations: int = 2000
    learning_rate: float = 0.05
    depth: int = 6
    l2_leaf_reg: float = 3.0
    rsm: float = 0.8
    random_strength: float = 1.0
    early_stopping_rounds: int = 50
    eval_metric: str = "Logloss"
    random_state: int = 42
    thread_count: int = 1

    def __post_init__(self) -> None:
        if self.iterations < 1 or self.early_stopping_rounds < 1:
            raise ModelingConfigError("iterations và early_stopping_rounds phải >= 1")
        if not 0.0 < self.learning_rate <= 1.0:
            raise ModelingConfigError("learning_rate phải nằm trong (0, 1]")
        if not 1 <= self.depth <= 16:
            raise ModelingConfigError("depth phải nằm trong [1, 16]")
        if self.l2_leaf_reg < 0 or self.random_strength < 0:
            raise ModelingConfigError("l2_leaf_reg và random_strength phải >= 0")
        if not 0.0 < self.rsm <= 1.0:
            raise ModelingConfigError("rsm phải nằm trong (0, 1]")
        if not isinstance(self.eval_metric, str) or not self.eval_metric.strip():
            raise ModelingConfigError("eval_metric không được rỗng")


MODEL_TYPES: Final[tuple[str, ...]] = ("lightgbm", "xgboost", "catboost")


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Metric settings for ``evaluate`` and ``evaluate_by_cutoff``."""

    target_col: str = "target"
    cutoff_col: str = "cutoff_day"
    top_fraction: float = 0.1
    n_calibration_bins: int = 10
    n_gains_bins: int = 10

    def __post_init__(self) -> None:
        if not self.target_col.strip() or not self.cutoff_col.strip():
            raise ModelingConfigError("Tên cột nhãn/cutoff không được rỗng")
        if self.target_col == self.cutoff_col:
            raise ModelingConfigError("target_col và cutoff_col không được trùng nhau")
        if not 0.0 < self.top_fraction <= 1.0:
            raise ModelingConfigError("top_fraction phải nằm trong (0, 1]")
        if self.n_calibration_bins < 2:
            raise ModelingConfigError("n_calibration_bins phải >= 2")
        if self.n_gains_bins < 2:
            raise ModelingConfigError("n_gains_bins phải >= 2")


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """All clusters used by ``run_training_pipeline``.

    ``model_type`` selects which of ``model`` (LightGBM), ``xgboost`` or ``catboost`` is trained;
    the other two are kept only so one config object describes every algorithm.
    ``apply_preprocessor`` stays ``False`` until ``fit_preprocessor`` /
    ``apply_preprocessor`` are implemented (LightGBM handles null natively).
    """

    split: SplitConfig = field(default_factory=SplitConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    apply_preprocessor: bool = False
    model_type: str = "lightgbm"
    xgboost: XGBoostConfig = field(default_factory=XGBoostConfig)
    catboost: CatBoostConfig = field(default_factory=CatBoostConfig)

    @property
    def active_model_config(self) -> ModelConfig | XGBoostConfig | CatBoostConfig:
        """Hyperparameter config of the selected ``model_type``."""
        return {"lightgbm": self.model, "xgboost": self.xgboost, "catboost": self.catboost}[
            self.model_type
        ]

    def __post_init__(self) -> None:
        if self.model_type not in MODEL_TYPES:
            raise ModelingConfigError(f"model_type phải thuộc {MODEL_TYPES}")
        targets = {self.split.target_col, self.preprocess.target_col, self.evaluation.target_col}
        if len(targets) != 1:
            raise ModelingConfigError("target_col phải giống nhau ở split, preprocess và evaluation")
        if self.split.cutoff_col != self.evaluation.cutoff_col:
            raise ModelingConfigError("cutoff_col phải giống nhau ở split và evaluation")


split_config: Final = SplitConfig()
preprocess_config: Final = PreprocessConfig()
model_config: Final = ModelConfig()
eval_config: Final = EvalConfig()
pipeline_config: Final = PipelineConfig()
