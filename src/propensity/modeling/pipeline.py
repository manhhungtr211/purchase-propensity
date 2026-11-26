"""End-to-end training pipeline built on the point-in-time feature and label extractors.

``run_training_pipeline`` : features -> labels -> join -> temporal split -> (preprocess)
                            -> fit -> predict -> evaluate.
``save_artifacts``        : write the model, parameters, predictions and metrics to disk.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from propensity.features import PointInTimeFeatureExtractor, PointInTimeLabelExtractor
from propensity.modeling.config import PipelineConfig, pipeline_config
from propensity.modeling.dataset import (
    build_training_frame,
    split_by_cutoff,
    summarize_splits,
)
from propensity.modeling.model import (
    TrainedModel,
    evaluate,
    evaluate_by_cutoff,
    fit_model,
    predict_proba,
)
from propensity.modeling.preprocess import (
    PreprocessParams,
    apply_preprocessor,
    fit_preprocessor,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Everything produced by one training run."""

    model: TrainedModel
    params: PreprocessParams | None
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    calibration: pd.DataFrame
    metrics_by_cutoff: pd.DataFrame
    split_summary: pd.DataFrame


def run_training_pipeline(
    baskets_df: pd.DataFrame,
    household_day_df: pd.DataFrame,
    config: PipelineConfig = pipeline_config,
) -> TrainingResult:
    """Run the whole training workflow on the two pre-joined tables."""
    sc = config.split

    features = PointInTimeFeatureExtractor(
        baskets_df, household_day_df
    ).extract_multi_cutoff_features()
    labels = PointInTimeLabelExtractor(baskets_df).extract_multi_cutoff_labels()
    frame = build_training_frame(features, labels, sc)

    parts = dict(zip(sc.split_names, split_by_cutoff(frame, sc)))
    split_summary = summarize_splits(pd.concat(parts.values(), ignore_index=True), sc)

    params: PreprocessParams | None = None
    if config.apply_preprocessor:
        params = fit_preprocessor(parts[sc.train_name], config.preprocess)
        parts = {name: apply_preprocessor(part, params) for name, part in parts.items()}

    model = fit_model(
        parts[sc.train_name], parts[sc.val_name], config.model, config.preprocess
    )
    logger.info("Fitted model with %d trees.", model.best_iteration)

    key_cols = [sc.household_col, sc.cutoff_col, sc.split_col, sc.target_col]
    prediction_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, float | str]] = []
    calibration_frames: list[pd.DataFrame] = []
    by_cutoff_frames: list[pd.DataFrame] = []

    for name, part in parts.items():
        y_prob = predict_proba(model, part)
        prediction_frames.append(part[key_cols].assign(y_prob=y_prob))

        result = evaluate(part, y_prob, config.evaluation)
        metric_rows.append({sc.split_col: name, **result.metrics})
        calibration_frames.append(
            result.calibration.assign(**{sc.split_col: name})[
                [sc.split_col, *result.calibration.columns]
            ]
        )
        by_cutoff = evaluate_by_cutoff(part, y_prob, config.evaluation)
        by_cutoff_frames.append(by_cutoff.assign(**{sc.split_col: name})[
            [sc.split_col, *by_cutoff.columns]
        ])

    return TrainingResult(
        model=model,
        params=params,
        predictions=pd.concat(prediction_frames, ignore_index=True),
        metrics=pd.DataFrame(metric_rows),
        calibration=pd.concat(calibration_frames, ignore_index=True),
        metrics_by_cutoff=pd.concat(by_cutoff_frames, ignore_index=True),
        split_summary=split_summary,
    )


def save_artifacts(result: TrainingResult, out_dir: str | Path) -> dict[str, Path]:
    """Write model, preprocess params (if any), predictions and metrics into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {
        "model": out / "model.txt",
        "model_meta": out / "model_meta.json",
        "predictions": out / "predictions.parquet",
        "metrics": out / "metrics.csv",
        "calibration": out / "calibration.csv",
        "metrics_by_cutoff": out / "metrics_by_cutoff.csv",
        "split_summary": out / "split_summary.csv",
    }

    model = result.model
    model.classifier.booster_.save_model(
        str(paths["model"]), num_iteration=model.best_iteration
    )
    paths["model_meta"].write_text(
        json.dumps(
            {
                "feature_columns": list(model.feature_columns),
                "best_iteration": model.best_iteration,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if result.params is not None:
        paths["preprocess_params"] = out / "preprocess_params.json"
        paths["preprocess_params"].write_text(
            json.dumps(asdict(result.params), indent=2), encoding="utf-8"
        )

    result.predictions.to_parquet(paths["predictions"], index=False)
    result.metrics.to_csv(paths["metrics"], index=False)
    result.calibration.to_csv(paths["calibration"], index=False)
    result.metrics_by_cutoff.to_csv(paths["metrics_by_cutoff"], index=False)
    result.split_summary.to_csv(paths["split_summary"], index=False)
    return paths
