"""End-to-end training pipeline built on the point-in-time feature and label extractors.

``run_training_pipeline`` : features -> labels -> join -> temporal split -> (preprocess)
                            -> fit -> predict -> evaluate.
``save_artifacts``        : write the model, parameters, predictions and metrics to disk.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from propensity.features import PointInTimeFeatureExtractor, PointInTimeLabelExtractor
from propensity.config.features import PointInTimeFeatureConfig
from propensity.data.loader import HouseholdTables
from propensity.modeling.boosters import MODEL_FILES, fit_by_type, save_model_file
from propensity.config.modeling import PipelineConfig, pipeline_config
from propensity.modeling.dataset import (
    build_training_frame,
    split_by_cutoff,
    summarize_splits,
)
from propensity.modeling.model import (
    TrainedModel,
    evaluate,
    evaluate_by_cutoff,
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
    gains: pd.DataFrame = field(default_factory=pd.DataFrame)
    config: PipelineConfig | None = None
    feature_config: PointInTimeFeatureConfig | None = None
    data_info: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)


def _describe_data(
    baskets_df: pd.DataFrame,
    household_day_df: pd.DataFrame,
    frame: pd.DataFrame,
    household_tables: HouseholdTables | None,
    feature_config: PointInTimeFeatureConfig,
) -> dict[str, Any]:
    """Cheap fingerprint of the inputs of one run (sizes, day range, content hash)."""
    sc = feature_config.schema
    key_cols = [sc.household_col, sc.basket_col, sc.day_col, sc.basket_spend_col]
    content = int(pd.util.hash_pandas_object(baskets_df[key_cols], index=False).sum() % (2**63))
    info: dict[str, Any] = {
        "baskets_rows": len(baskets_df),
        "baskets_households": int(baskets_df[sc.household_col].nunique()),
        "day_min": int(baskets_df[sc.day_col].min()),
        "day_max": int(baskets_df[sc.day_col].max()),
        "baskets_content_hash": f"{content:016x}",
        "household_day_rows": len(household_day_df),
        "training_frame_rows": len(frame),
        "household_tables_used": household_tables is not None,
    }
    if household_tables is not None:
        info["household_tables_rows"] = {
            name: len(getattr(household_tables, name))
            for name in ("demographics", "campaign_table", "campaign_desc", "coupon_redempt")
        }
    return info


def build_split_parts(
    baskets_df: pd.DataFrame,
    household_day_df: pd.DataFrame,
    config: PipelineConfig = pipeline_config,
    household_tables: HouseholdTables | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, PointInTimeFeatureExtractor]:
    """Features -> labels -> join -> temporal split.

    Returns ``(parts, split_summary, frame, extractor)`` where ``parts`` maps split name to
    its rows. Shared by the model pipeline and the rule baselines.
    """
    sc = config.split
    extra = (
        {}
        if household_tables is None
        else {
            "demographics": household_tables.demographics,
            "campaign_table": household_tables.campaign_table,
            "campaign_desc": household_tables.campaign_desc,
            "coupon_redempt": household_tables.coupon_redempt,
        }
    )
    extractor = PointInTimeFeatureExtractor(baskets_df, household_day_df, **extra)
    features = extractor.extract_multi_cutoff_features()
    labels = PointInTimeLabelExtractor(baskets_df).extract_multi_cutoff_labels()
    frame = build_training_frame(features, labels, sc)

    parts = dict(zip(sc.split_names, split_by_cutoff(frame, sc)))
    split_summary = summarize_splits(pd.concat(parts.values(), ignore_index=True), sc)
    return parts, split_summary, frame, extractor


def evaluate_parts(
    parts: dict[str, pd.DataFrame],
    predict: Callable[[pd.DataFrame], Any],
    config: PipelineConfig,
) -> dict[str, pd.DataFrame]:
    """Predict and evaluate every split; returns the five result tables (one row set per split)."""
    sc = config.split
    key_cols = [sc.household_col, sc.cutoff_col, sc.split_col, sc.target_col]
    prediction_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, float | str]] = []
    calibration_frames: list[pd.DataFrame] = []
    gains_frames: list[pd.DataFrame] = []
    by_cutoff_frames: list[pd.DataFrame] = []

    def with_split(table: pd.DataFrame, name: str) -> pd.DataFrame:
        return table.assign(**{sc.split_col: name})[[sc.split_col, *table.columns]]

    for name, part in parts.items():
        y_prob = predict(part)
        prediction_frames.append(part[key_cols].assign(y_prob=y_prob))

        result = evaluate(part, y_prob, config.evaluation)
        metric_rows.append({sc.split_col: name, **result.metrics})
        calibration_frames.append(with_split(result.calibration, name))
        gains_frames.append(with_split(result.gains, name))
        by_cutoff_frames.append(
            with_split(evaluate_by_cutoff(part, y_prob, config.evaluation), name)
        )

    return {
        "predictions": pd.concat(prediction_frames, ignore_index=True),
        "metrics": pd.DataFrame(metric_rows),
        "calibration": pd.concat(calibration_frames, ignore_index=True),
        "gains": pd.concat(gains_frames, ignore_index=True),
        "metrics_by_cutoff": pd.concat(by_cutoff_frames, ignore_index=True),
    }


def run_training_pipeline(
    baskets_df: pd.DataFrame,
    household_day_df: pd.DataFrame,
    config: PipelineConfig = pipeline_config,
    household_tables: HouseholdTables | None = None,
) -> TrainingResult:
    """Run the whole training workflow on the two pre-joined tables.

    ``household_tables`` (from ``load_household_tables``) adds demographic and
    campaign/redemption features; without it those feature groups are left out.
    """
    sc = config.split
    t_start = time.perf_counter()

    parts, split_summary, frame, extractor = build_split_parts(
        baskets_df, household_day_df, config, household_tables
    )

    params: PreprocessParams | None = None
    if config.apply_preprocessor:
        params = fit_preprocessor(parts[sc.train_name], config.preprocess)
        parts = {name: apply_preprocessor(part, params) for name, part in parts.items()}

    model = fit_by_type(parts[sc.train_name], parts[sc.val_name], config)
    logger.info("Fitted %s with %d trees.", model.model_type, model.best_iteration)

    tables = evaluate_parts(parts, lambda part: predict_proba(model, part), config)

    t_end = time.perf_counter()
    return TrainingResult(
        model=model,
        params=params,
        predictions=tables["predictions"],
        metrics=tables["metrics"],
        calibration=tables["calibration"],
        metrics_by_cutoff=tables["metrics_by_cutoff"],
        split_summary=split_summary,
        gains=tables["gains"],
        config=config,
        feature_config=extractor.config,
        data_info=_describe_data(
            baskets_df, household_day_df, frame, household_tables, extractor.config
        ),
        timings={"pipeline_seconds": round(t_end - t_start, 3)},
    )


def save_artifacts(result: TrainingResult, out_dir: str | Path) -> dict[str, Path]:
    """Write model, preprocess params (if any), predictions and metrics into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {
        "model": out / MODEL_FILES[result.model.model_type],
        "model_meta": out / "model_meta.json",
        "predictions": out / "predictions.parquet",
        "metrics": out / "metrics.csv",
        "calibration": out / "calibration.csv",
        "metrics_by_cutoff": out / "metrics_by_cutoff.csv",
        "split_summary": out / "split_summary.csv",
    }

    model = result.model
    save_model_file(model, paths["model"])
    paths["model_meta"].write_text(
        json.dumps(
            {
                "model_type": model.model_type,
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
    if not result.gains.empty:
        paths["gains"] = out / "gains.csv"
        result.gains.to_csv(paths["gains"], index=False)
    return paths
