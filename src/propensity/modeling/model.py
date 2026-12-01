"""Train the main model (LightGBM) and evaluate probabilistic predictions.

* ``fit_model``          - fit on train, early stopping on the validation split.
* ``predict_proba``      - probability of the positive class.
* ``evaluate``           - ROC-AUC, PR-AUC, log loss, Brier, Precision@K and Lift@K for the top
                           fraction, a calibration table and a gains (decile) table.
* ``evaluate_by_cutoff`` - the same metrics per cutoff (stability over time).

Ranking and probability metrics come from ``sklearn.metrics``; lift and calibration are
computed here. Install the ``ml`` extra (lightgbm, scikit-learn). LightGBM is imported
lazily inside ``fit_model``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from propensity.config.modeling import (
    EvalConfig,
    ModelConfig,
    PreprocessConfig,
    eval_config,
    model_config,
    preprocess_config,
)
from propensity.modeling.preprocess import select_model_columns


class ModelError(ValueError):
    """Raised when model inputs or prediction arguments are invalid."""


@dataclass(frozen=True, slots=True)
class TrainedModel:
    """Fitted classifier plus the exact feature columns (and order) it was trained on."""

    classifier: Any
    feature_columns: tuple[str, ...]
    best_iteration: int
    model_type: str = "lightgbm"
    categorical_columns: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Scalar metrics and the calibration table of one evaluation."""

    metrics: dict[str, float]
    calibration: pd.DataFrame
    gains: pd.DataFrame = field(default_factory=pd.DataFrame)


def _import_lightgbm() -> Any:
    try:
        import lightgbm
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ModelError(
            "Cần cài lightgbm để huấn luyện (ví dụ: uv sync --extra ml)"
        ) from exc
    return lightgbm


# ------------------------------------------------------------------- training
def fit_model(
    train: pd.DataFrame,
    val: pd.DataFrame,
    config: ModelConfig = model_config,
    preprocess: PreprocessConfig = preprocess_config,
) -> TrainedModel:
    """Fit LightGBM on ``train`` and stop early on ``val`` (``random_state`` fixed in config)."""
    x_train, y_train = select_model_columns(train, preprocess)
    x_val, y_val = select_model_columns(val, preprocess)
    if list(x_train.columns) != list(x_val.columns):
        raise ModelError("Train và val phải có cùng danh sách cột feature theo cùng thứ tự")
    if y_train.nunique() < 2 or y_val.nunique() < 2:
        raise ModelError("Train và val đều cần có cả hai lớp (0 và 1)")

    lgb = _import_lightgbm()
    classifier = lgb.LGBMClassifier(
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        num_leaves=config.num_leaves,
        min_child_samples=config.min_child_samples,
        subsample=config.subsample,
        subsample_freq=1,
        colsample_bytree=config.colsample_bytree,
        reg_lambda=config.reg_lambda,
        random_state=config.random_state,
        deterministic=True,
        n_jobs=config.n_jobs,
        verbose=-1,
    )
    classifier.fit(
        x_train,
        y_train,
        eval_X=x_val,
        eval_y=y_val,
        eval_metric=config.eval_metric,
        callbacks=[lgb.early_stopping(config.early_stopping_rounds, verbose=False)],
    )
    best = classifier.best_iteration_ or config.n_estimators
    return TrainedModel(
        classifier=classifier,
        feature_columns=tuple(x_train.columns),
        best_iteration=int(best),
    )


def predict_proba(model: TrainedModel, frame: pd.DataFrame) -> pd.Series:
    """Positive-class probability for every row of ``frame`` (same index as ``frame``)."""
    missing = [c for c in model.feature_columns if c not in frame.columns]
    if missing:
        raise ModelError(f"Bảng thiếu cột feature của mô hình: {missing}")
    if frame.empty:
        raise ModelError("Bảng đầu vào rỗng")
    if model.model_type != "lightgbm":
        from propensity.modeling.boosters import (
            predict_positive,  # avoids a circular import
        )

        proba = predict_positive(model, frame[list(model.feature_columns)])
    else:
        proba = model.classifier.predict_proba(
            frame[list(model.feature_columns)], num_iteration=model.best_iteration
        )[:, 1]
    return pd.Series(proba, index=frame.index, name="y_prob")


# ----------------------------------------------------------------- evaluation
def evaluate(
    frame: pd.DataFrame,
    y_prob: Any,
    config: EvalConfig = eval_config,
) -> EvaluationResult:
    """Metrics and calibration table for ``y_prob`` against ``frame[target_col]``."""
    y, p = _validate_eval_inputs(frame, y_prob, config)
    return EvaluationResult(
        metrics=_compute_metrics(y, p, config),
        calibration=_calibration_table(y, p, config),
        gains=_gains_table(y, p, config),
    )


def evaluate_by_cutoff(
    frame: pd.DataFrame,
    y_prob: Any,
    config: EvalConfig = eval_config,
) -> pd.DataFrame:
    """One row per cutoff with the scalar metrics (NaN when a cutoff has a single class)."""
    if config.cutoff_col not in frame.columns:
        raise ModelError(f"Bảng thiếu cột {config.cutoff_col!r}")
    y, p = _validate_eval_inputs(frame, y_prob, config)
    cutoffs = frame[config.cutoff_col].to_numpy()

    rows: list[dict[str, float]] = []
    for cutoff in np.unique(cutoffs):
        mask = cutoffs == cutoff
        rows.append(
            {config.cutoff_col: cutoff, **_compute_metrics(y[mask], p[mask], config)}
        )
    return pd.DataFrame(rows)


def _validate_eval_inputs(
    frame: pd.DataFrame, y_prob: Any, config: EvalConfig
) -> tuple[np.ndarray, np.ndarray]:
    if config.target_col not in frame.columns:
        raise ModelError(f"Bảng thiếu cột nhãn {config.target_col!r}")
    if frame.empty:
        raise ModelError("Bảng đánh giá rỗng")

    target = frame[config.target_col]
    if target.isna().any() or not target.isin((0, 1)).all():
        raise ModelError(f"Cột nhãn {config.target_col!r} chỉ được nhận giá trị 0 hoặc 1")

    p = np.asarray(y_prob, dtype="float64")
    if p.ndim != 1 or len(p) != len(frame):
        raise ModelError("y_prob phải là mảng 1 chiều cùng độ dài với bảng")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ModelError("y_prob phải hữu hạn và nằm trong [0, 1]")
    return target.to_numpy(dtype="int64"), p


def _compute_metrics(y: np.ndarray, p: np.ndarray, config: EvalConfig) -> dict[str, float]:
    has_both_classes = 0 < int(y.sum()) < len(y)
    return {
        "n_rows": float(len(y)),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)) if has_both_classes else math.nan,
        "pr_auc": float(average_precision_score(y, p)) if y.any() else math.nan,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "precision_top": _precision_top(y, p, config.top_fraction),
        "lift_top": _lift_top(y, p, config.top_fraction),
    }


def _precision_top(y: np.ndarray, p: np.ndarray, top_fraction: float) -> float:
    """Precision@K: positive rate among the top ``top_fraction`` rows by score.

    Ties in score are broken by row order (stable sort).
    """
    k = max(1, math.ceil(top_fraction * len(y)))
    top = np.argsort(-p, kind="mergesort")[:k]
    return float(y[top].mean())


def _lift_top(y: np.ndarray, p: np.ndarray, top_fraction: float) -> float:
    """Lift@K: Precision@K divided by the base rate."""
    base_rate = float(y.mean())
    if base_rate == 0.0:
        return math.nan
    return _precision_top(y, p, top_fraction) / base_rate


def _gains_table(y: np.ndarray, p: np.ndarray, config: EvalConfig) -> pd.DataFrame:
    """Cumulative gains by score group (equal-size groups, best scores first).

    ``precision_at_k`` / ``lift_at_k`` are Precision / Lift of everything up to and including
    the group; ``gain`` is the share of all positives captured by the top groups.
    """
    n_bins = min(config.n_gains_bins, len(y))
    order = np.argsort(-p, kind="mergesort")
    group = np.empty(len(y), dtype="int64")
    group[order] = np.arange(len(y)) * n_bins // len(y) + 1
    table = (
        pd.DataFrame({"group": group, "y": y})
        .groupby("group")
        .agg(n=("y", "size"), n_pos=("y", "sum"))
        .reset_index()
    )
    total_pos = int(y.sum())
    base_rate = float(y.mean())
    table["cum_n"] = table["n"].cumsum()
    table["cum_pos"] = table["n_pos"].cumsum()
    table["cum_pop_share"] = table["cum_n"] / len(y)
    table["precision"] = table["n_pos"] / table["n"]
    table["precision_at_k"] = table["cum_pos"] / table["cum_n"]
    table["gain"] = table["cum_pos"] / total_pos if total_pos else math.nan
    table["lift_at_k"] = table["precision_at_k"] / base_rate if total_pos else math.nan
    return table


def _calibration_table(y: np.ndarray, p: np.ndarray, config: EvalConfig) -> pd.DataFrame:
    """Equal-size score bins (ties broken by row order): mean prediction vs observed rate."""
    n_bins = min(config.n_calibration_bins, len(y))
    ranks = pd.Series(p).rank(method="first")
    bins = pd.qcut(ranks, q=n_bins, labels=False).astype("int64") + 1
    table = (
        pd.DataFrame({"bin": bins.to_numpy(), "p": p, "y": y})
        .groupby("bin")
        .agg(n=("y", "size"), mean_pred=("p", "mean"), observed_rate=("y", "mean"))
        .reset_index()
    )
    return table
