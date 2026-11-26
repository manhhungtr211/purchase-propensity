"""Training pipeline building blocks."""

from propensity.modeling.config import (
    EvalConfig,
    ModelConfig,
    ModelingConfigError,
    PipelineConfig,
    PreprocessConfig,
    SplitConfig,
    eval_config,
    model_config,
    pipeline_config,
    preprocess_config,
    split_config,
)
from propensity.modeling.dataset import (
    DatasetError,
    build_training_frame,
    split_by_cutoff,
    summarize_splits,
)
from propensity.modeling.model import (
    EvaluationResult,
    ModelError,
    TrainedModel,
    evaluate,
    evaluate_by_cutoff,
    fit_model,
    predict_proba,
)
from propensity.modeling.pipeline import (
    TrainingResult,
    run_training_pipeline,
    save_artifacts,
)
from propensity.modeling.preprocess import (
    PreprocessError,
    PreprocessParams,
    apply_preprocessor,
    fit_preprocessor,
    select_model_columns,
)

__all__ = [
    "DatasetError",
    "EvalConfig",
    "EvaluationResult",
    "ModelConfig",
    "ModelError",
    "ModelingConfigError",
    "PipelineConfig",
    "PreprocessConfig",
    "PreprocessError",
    "PreprocessParams",
    "SplitConfig",
    "TrainedModel",
    "TrainingResult",
    "apply_preprocessor",
    "build_training_frame",
    "eval_config",
    "evaluate",
    "evaluate_by_cutoff",
    "fit_model",
    "fit_preprocessor",
    "model_config",
    "pipeline_config",
    "predict_proba",
    "preprocess_config",
    "run_training_pipeline",
    "save_artifacts",
    "select_model_columns",
    "split_by_cutoff",
    "split_config",
    "summarize_splits",
]
