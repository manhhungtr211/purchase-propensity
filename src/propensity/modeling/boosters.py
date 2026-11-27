"""Model-type dispatch for LightGBM, XGBoost and CatBoost.

* ``fit_by_type``        - fit the model selected by ``PipelineConfig.model_type``.
* ``fit_xgboost`` / ``fit_catboost`` - the two non-LightGBM trainers (``fit_model`` stays LightGBM).
* ``predict_positive``   - positive-class probability for an XGBoost / CatBoost ``TrainedModel``.
* ``feature_importance`` - ``(importance_type, {feature: value})`` of any ``TrainedModel``.
* ``save_model_file``    - write the fitted model in its native format.

All three algorithms train on the same ``train`` / ``val`` frames and stop early on the validation
log loss. XGBoost and CatBoost are imported lazily; install the ``ml`` extra.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from propensity.modeling.config import (
    CatBoostConfig,
    PipelineConfig,
    PreprocessConfig,
    XGBoostConfig,
)
from propensity.modeling.model import ModelError, TrainedModel, fit_model
from propensity.modeling.preprocess import select_model_columns

MODEL_FILES = {"lightgbm": "model.txt", "xgboost": "model.json", "catboost": "model.cbm"}
_CAT_MISSING = "__missing__"


def _import(name: str) -> Any:
    try:
        return __import__(name)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ModelError(f"Cần cài {name} để huấn luyện (ví dụ: uv sync --extra ml)") from exc


def _split_xy(
    train: pd.DataFrame, val: pd.DataFrame, preprocess: PreprocessConfig
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    x_train, y_train = select_model_columns(train, preprocess)
    x_val, y_val = select_model_columns(val, preprocess)
    if list(x_train.columns) != list(x_val.columns):
        raise ModelError("Train và val phải có cùng danh sách cột feature theo cùng thứ tự")
    if y_train.nunique() < 2 or y_val.nunique() < 2:
        raise ModelError("Train và val đều cần có cả hai lớp (0 và 1)")
    return x_train, y_train, x_val, y_val


def _category_columns(x: pd.DataFrame) -> list[str]:
    return [c for c in x.columns if isinstance(x[c].dtype, pd.CategoricalDtype)]


def _catboost_frame(x: pd.DataFrame, cat_columns: tuple[str, ...]) -> pd.DataFrame:
    """CatBoost needs string categoricals (missing -> a fixed token) and numeric booleans."""
    out = x.copy()
    for c in cat_columns:
        out[c] = out[c].astype("object").where(out[c].notna(), _CAT_MISSING).astype(str)
    for c in out.columns:
        if pd.api.types.is_bool_dtype(out[c]):
            out[c] = out[c].astype("int8")
    return out


# ------------------------------------------------------------------- training
def fit_xgboost(
    train: pd.DataFrame,
    val: pd.DataFrame,
    config: XGBoostConfig,
    preprocess: PreprocessConfig,
) -> TrainedModel:
    """Fit XGBoost (histogram trees, native categoricals) with early stopping on ``val``."""
    x_train, y_train, x_val, y_val = _split_xy(train, val, preprocess)
    xgb = _import("xgboost")
    classifier = xgb.XGBClassifier(
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        max_depth=config.max_depth,
        min_child_weight=config.min_child_weight,
        subsample=config.subsample,
        colsample_bytree=config.colsample_bytree,
        reg_lambda=config.reg_lambda,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
        tree_method="hist",
        enable_categorical=True,
        eval_metric=config.eval_metric,
        early_stopping_rounds=config.early_stopping_rounds,
        verbosity=0,
    )
    classifier.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    return TrainedModel(
        classifier=classifier,
        feature_columns=tuple(x_train.columns),
        best_iteration=int(classifier.best_iteration) + 1,
        model_type="xgboost",
    )


def fit_catboost(
    train: pd.DataFrame,
    val: pd.DataFrame,
    config: CatBoostConfig,
    preprocess: PreprocessConfig,
) -> TrainedModel:
    """Fit CatBoost (symmetric trees) with early stopping on ``val``; ``category`` columns are
    passed as CatBoost categorical features."""
    x_train, y_train, x_val, y_val = _split_xy(train, val, preprocess)
    cat_columns = tuple(_category_columns(x_train))
    cb = _import("catboost")
    classifier = cb.CatBoostClassifier(
        iterations=config.iterations,
        learning_rate=config.learning_rate,
        depth=config.depth,
        l2_leaf_reg=config.l2_leaf_reg,
        rsm=config.rsm,
        random_strength=config.random_strength,
        random_seed=config.random_state,
        thread_count=config.thread_count,
        loss_function="Logloss",
        eval_metric=config.eval_metric,
        od_type="Iter",
        od_wait=config.early_stopping_rounds,
        use_best_model=True,
        cat_features=list(cat_columns),
        allow_writing_files=False,
        verbose=False,
    )
    classifier.fit(
        _catboost_frame(x_train, cat_columns),
        y_train,
        eval_set=(_catboost_frame(x_val, cat_columns), y_val),
    )
    return TrainedModel(
        classifier=classifier,
        feature_columns=tuple(x_train.columns),
        best_iteration=int(classifier.get_best_iteration()) + 1,
        model_type="catboost",
        categorical_columns=cat_columns,
    )


def fit_by_type(train: pd.DataFrame, val: pd.DataFrame, config: PipelineConfig) -> TrainedModel:
    """Fit the algorithm named by ``config.model_type`` using its own hyperparameter config."""
    kind = config.model_type
    if kind == "lightgbm":
        return fit_model(train, val, config.model, config.preprocess)
    if kind == "xgboost":
        return fit_xgboost(train, val, config.xgboost, config.preprocess)
    if kind == "catboost":
        return fit_catboost(train, val, config.catboost, config.preprocess)
    raise ModelError(f"model_type không hợp lệ: {kind!r}")


# ----------------------------------------------------------------- prediction
def predict_positive(model: TrainedModel, x: pd.DataFrame) -> Any:
    """Positive-class probabilities (numpy array) of an XGBoost or CatBoost model."""
    if model.model_type == "xgboost":
        return model.classifier.predict_proba(x, iteration_range=(0, model.best_iteration))[:, 1]
    if model.model_type == "catboost":
        frame = _catboost_frame(x, model.categorical_columns)
        return model.classifier.predict_proba(frame, ntree_end=model.best_iteration)[:, 1]
    raise ModelError(f"predict_positive không dùng cho model_type {model.model_type!r}")


# --------------------------------------------------------- importance and saving
def feature_importance(model: TrainedModel) -> tuple[str, dict[str, float]]:
    """``(importance_type, values)`` per feature, largest first.

    LightGBM and XGBoost report total gain. CatBoost reports ``PredictionValuesChange`` (a
    normalised score), which is not on the same scale, so compare within one algorithm only.
    """
    names = list(model.feature_columns)
    if model.model_type == "lightgbm":
        kind = "gain"
        values = model.classifier.booster_.feature_importance(
            importance_type="gain", iteration=model.best_iteration
        )
        scores = dict(zip(names, (float(v) for v in values)))
    elif model.model_type == "xgboost":
        kind = "gain"
        raw = model.classifier.get_booster().get_score(importance_type="total_gain")
        scores = {n: float(raw.get(n, 0.0)) for n in names}
    elif model.model_type == "catboost":
        kind = "prediction_values_change"
        values = model.classifier.get_feature_importance()
        scores = dict(zip(names, (float(v) for v in values)))
    else:
        raise ModelError(f"model_type không hợp lệ: {model.model_type!r}")
    ordered = sorted(scores.items(), key=lambda kv: -kv[1])
    return kind, {n: round(v, 4) for n, v in ordered}


def save_model_file(model: TrainedModel, path: str | Path) -> None:
    """Write the fitted model in its native format (``MODEL_FILES`` gives the usual name)."""
    target = str(path)
    if model.model_type == "lightgbm":
        model.classifier.booster_.save_model(target, num_iteration=model.best_iteration)
    elif model.model_type == "xgboost" or model.model_type == "catboost":
        model.classifier.save_model(target)
    else:
        raise ModelError(f"model_type không hợp lệ: {model.model_type!r}")
