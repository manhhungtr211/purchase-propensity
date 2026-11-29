"""SHAP values of saved LightGBM / XGBoost / CatBoost runs, from each library's native TreeSHAP.

``load_model``        : read a run folder (``model.txt`` / ``model.json`` / ``model.cbm`` +
                        ``model_meta.json``) without retraining.
``sample_rows``       : reproducible sample stratified by cutoff (same rows for every model).
``shap_values``       : per-row contributions on the log-odds scale, plus the base value. For every
                        row ``base + sum(contributions) == raw margin`` of the model.
``global_importance`` : mean |SHAP|, signed mean, share of the total, rank and direction per feature.
``group_importance``  : net contribution of each feature group (row-wise signed sum, then mean |.|).
``compare_models``    : ranks and shares of the top features of several models side by side.

The values explain the model's predictions, not causal effects. Correlated features share credit.
No ``shap`` package is needed (``tree_path_dependent`` attribution of each library).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from propensity.modeling.boosters import MODEL_FILES, _catboost_frame, _import

META_FILE = "model_meta.json"
OTHER_GROUP = "Khác"


class ShapError(ValueError):
    """Raised when a model cannot be loaded or explained."""


@dataclass(frozen=True, slots=True)
class LoadedModel:
    """A saved model ready for prediction / SHAP."""

    model_type: str
    booster: Any
    feature_columns: tuple[str, ...]
    best_iteration: int
    categorical_columns: tuple[str, ...] = ()
    source: str = ""


@dataclass(frozen=True, slots=True)
class ShapResult:
    """Contributions (rows x features, log-odds), base value and raw margin of each row."""

    model_type: str
    values: pd.DataFrame
    base_value: float
    raw_margin: pd.Series


# ------------------------------------------------------------------------ load
def load_model(run_dir: str | Path) -> LoadedModel:
    """Load the model file of a run folder written by ``save_artifacts``."""
    folder = Path(run_dir)
    meta_path = folder / META_FILE
    if not meta_path.is_file():
        raise ShapError(f"Không tìm thấy {META_FILE} trong {folder}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_type = meta["model_type"]
    if model_type not in MODEL_FILES:
        raise ShapError(f"model_type không hợp lệ: {model_type!r}")
    path = folder / MODEL_FILES[model_type]
    if not path.is_file():
        raise ShapError(f"Không tìm thấy file model {path}")
    columns = tuple(meta["feature_columns"])
    best = int(meta["best_iteration"])

    categorical: tuple[str, ...] = ()
    if model_type == "lightgbm":
        booster = _import("lightgbm").Booster(model_file=str(path))
    elif model_type == "xgboost":
        booster = _import("xgboost").Booster()
        booster.load_model(str(path))
    else:
        booster = _import("catboost").CatBoostClassifier()
        booster.load_model(str(path))
        categorical = tuple(columns[i] for i in booster.get_cat_feature_indices())
    return LoadedModel(model_type, booster, columns, best, categorical, str(folder))


def _features(model: LoadedModel, frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in model.feature_columns if c not in frame.columns]
    if missing:
        raise ShapError(f"Bảng thiếu cột feature của model: {missing}")
    if frame.empty:
        raise ShapError("Bảng đầu vào rỗng")
    return frame[list(model.feature_columns)]


# ---------------------------------------------------------------------- sample
def sample_rows(
    frame: pd.DataFrame, n: int, by: str = "cutoff_day", seed: int = 42
) -> pd.DataFrame:
    """About ``n`` rows, the same fraction from every ``by`` group (whole frame if smaller)."""
    if n < 1:
        raise ShapError("n phải >= 1")
    if by not in frame.columns:
        raise ShapError(f"Bảng thiếu cột {by!r}")
    if n >= len(frame):
        return frame.copy()
    fraction = n / len(frame)
    picked = frame.groupby(by, group_keys=False).sample(frac=fraction, random_state=seed)
    return picked.sort_index()


# ------------------------------------------------------------------------ SHAP
def shap_values(model: LoadedModel, frame: pd.DataFrame) -> ShapResult:
    """Native TreeSHAP of ``model`` on ``frame`` (log-odds scale)."""
    x = _features(model, frame)
    if model.model_type == "lightgbm":
        contrib = model.booster.predict(x, pred_contrib=True)
        raw = model.booster.predict(x, raw_score=True)
    elif model.model_type == "xgboost":
        xgb = _import("xgboost")
        matrix = xgb.DMatrix(x, enable_categorical=True)
        window = (0, model.best_iteration)
        contrib = model.booster.predict(matrix, pred_contribs=True, iteration_range=window)
        raw = model.booster.predict(matrix, output_margin=True, iteration_range=window)
    else:
        cb = _import("catboost")
        pool = cb.Pool(_catboost_frame(x, model.categorical_columns), cat_features=list(model.categorical_columns))
        contrib = model.booster.get_feature_importance(pool, type="ShapValues")
        raw = model.booster.predict(pool, prediction_type="RawFormulaVal")

    contrib = np.asarray(contrib, dtype="float64")
    if contrib.shape != (len(x), len(model.feature_columns) + 1):
        raise ShapError(f"Kích thước SHAP không khớp: {contrib.shape}")
    values = pd.DataFrame(contrib[:, :-1], index=x.index, columns=list(model.feature_columns))
    return ShapResult(
        model_type=model.model_type,
        values=values,
        base_value=float(contrib[0, -1]),
        raw_margin=pd.Series(np.asarray(raw, dtype="float64"), index=x.index, name="raw_margin"),
    )


# ------------------------------------------------------------------- summaries
def _direction(values: pd.DataFrame, x: pd.DataFrame) -> pd.Series:
    """Spearman corr between a feature's value and its SHAP (NaN for categoricals / constants)."""
    out = {}
    for col in values.columns:
        series = x[col]
        if isinstance(series.dtype, pd.CategoricalDtype):
            out[col] = np.nan
            continue
        feat = series.astype("float64")
        mask = feat.notna()
        if mask.sum() < 3 or feat[mask].nunique() < 2 or values.loc[mask, col].nunique() < 2:
            out[col] = np.nan
            continue
        out[col] = float(feat[mask].rank().corr(values.loc[mask, col].rank()))
    return pd.Series(out)


def global_importance(result: ShapResult, x: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per feature: mean |SHAP|, signed mean, share, rank (and direction if ``x`` given).

    ``direction`` > 0: higher feature values push the prediction up.
    """
    values = result.values
    mean_abs = values.abs().mean()
    table = pd.DataFrame(
        {
            "feature": values.columns,
            "mean_abs_shap": mean_abs.to_numpy(),
            "mean_shap": values.mean().to_numpy(),
            "share": (mean_abs / mean_abs.sum()).to_numpy() if mean_abs.sum() > 0 else 0.0,
        }
    )
    if x is not None:
        table["direction"] = _direction(values, x.loc[values.index]).reindex(values.columns).to_numpy()
    table = table.sort_values(["mean_abs_shap", "feature"], ascending=[False, True], kind="mergesort")
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table.reset_index(drop=True)


def group_importance(result: ShapResult, groups: dict[str, list[str]]) -> pd.DataFrame:
    """Net contribution per group: signed SHAP summed over the group's columns per row, then mean |.|.

    Columns of the model not listed in any group form ``OTHER_GROUP``.
    """
    values = result.values
    assigned: dict[str, list[str]] = {}
    seen: set[str] = set()
    for name, columns in groups.items():
        present = [c for c in columns if c in values.columns and c not in seen]
        seen.update(present)
        if present:
            assigned[name] = present
    rest = [c for c in values.columns if c not in seen]
    if rest:
        assigned[OTHER_GROUP] = rest

    rows = []
    for name, columns in assigned.items():
        net = values[columns].sum(axis=1)
        rows.append(
            {
                "group": name,
                "n_features": len(columns),
                "mean_abs_net_shap": float(net.abs().mean()),
                "mean_net_shap": float(net.mean()),
                "sum_feature_mean_abs": float(values[columns].abs().mean().sum()),
            }
        )
    table = pd.DataFrame(rows)
    total = table["mean_abs_net_shap"].sum()
    table["share"] = table["mean_abs_net_shap"] / total if total > 0 else 0.0
    table = table.sort_values("mean_abs_net_shap", ascending=False, kind="mergesort").reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table


def compare_models(importances: dict[str, pd.DataFrame], top: int = 20) -> pd.DataFrame:
    """Features in the top ``top`` of any model, with each model's rank and share.

    ``n_models_top`` counts the models that put the feature in their top ``top``; rows are ordered by
    that count, then by mean rank.
    """
    if not importances:
        raise ShapError("Cần ít nhất một bảng importance")
    features: list[str] = []
    for table in importances.values():
        for f in table.loc[table["rank"] <= top, "feature"]:
            if f not in features:
                features.append(f)
    out = pd.DataFrame({"feature": features})
    rank_cols = []
    for name, table in importances.items():
        indexed = table.set_index("feature")
        out[f"rank_{name}"] = out["feature"].map(indexed["rank"])
        out[f"share_{name}"] = out["feature"].map(indexed["share"])
        rank_cols.append(f"rank_{name}")
    ranks = out[rank_cols]
    out["n_models_top"] = (ranks <= top).sum(axis=1)
    out["mean_rank"] = ranks.mean(axis=1)
    return out.sort_values(["n_models_top", "mean_rank"], ascending=[False, True], kind="mergesort").reset_index(
        drop=True
    )
