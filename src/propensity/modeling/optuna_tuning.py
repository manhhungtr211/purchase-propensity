"""Optuna search (random, then TPE) for LightGBM, XGBoost and CatBoost, resumable from SQLite.

One study per (model, sampler, feature set), named ``<model>__<sampler>__<features_hash>``. Studies
live in one SQLite file, so a lost connection or a restart loses at most the trial that was running.

``run_study``           : open the study with ``load_if_exists``, run only the trials still missing
                          and return every completed trial. A finished study is not run again.
                          ``sampler="tpe"`` first copies the completed random trials into the TPE
                          study (once, flagged ``warm_start``) so TPE starts with that history.
``study_table``         : completed trials as a table, best first.
``report_study``        : header + top trials; identical output for a fresh run and a re-read.
``select_top_trials``   : top-k after dropping unstable and near-duplicate trials.
``pick_one_se``         : the simplest trial within one standard error of the best.

The search and the selection rules live in ``propensity.modeling.search.StableTuner`` (generic, no
project imports); this module supplies the project's fit and scoring (``fit_by_type`` + ``evaluate``
+ ``evaluate_by_cutoff``), study naming and metadata, so results and stored studies are unchanged.

A trial fits on ``train``, early-stops on ``val`` and is scored on ``val``; ``test`` is never read.
The score spread across the ``val`` cutoffs (``val_cutoff_std``) is stored with each trial. Needs the
``ml`` extra (includes ``optuna``).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from propensity.modeling.boosters import fit_by_type
from propensity.modeling.config import MODEL_TYPES, PipelineConfig
from propensity.modeling.model import evaluate, evaluate_by_cutoff, predict_proba
from propensity.modeling.preprocess import select_model_columns
from propensity.modeling.random_search import (
    _CONFIG_FIELDS,
    HIGHER_IS_BETTER,
    TuningError,
    _with_model_params,
)
from propensity.modeling.registry import short_hash
from propensity.modeling.search import (
    DEFAULT_SPACES,
    WARM_START_KEY,  # noqa: F401  (re-exported: older code imports it from here)
    StableTuner,
    TunerError,
)

DATASET_NAME = "dunnhumby_complete_journey"
SAMPLERS = ("random", "tpe")

# (kind, low, high): "int", "float" or "log" (log-uniform float)
SEARCH_RANGES: dict[str, dict[str, tuple[str, float, float]]] = DEFAULT_SPACES


def _optuna() -> Any:
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise TuningError("Cần cài optuna (uv sync --extra ml)") from exc
    return optuna


# --------------------------------------------------------------------- naming
def study_name(model_type: str, sampler: str, features_hash: str) -> str:
    """``<model>__<sampler>__<features_hash>``."""
    if model_type not in MODEL_TYPES:
        raise TuningError(f"model_type phải thuộc {MODEL_TYPES}")
    if sampler not in SAMPLERS:
        raise TuningError(f"sampler phải thuộc {SAMPLERS}")
    return f"{model_type}__{sampler}__{features_hash}"


def storage_url(path: str | Path) -> str:
    """SQLite URL for ``path`` (parent folder is created)."""
    file = Path(path).resolve()
    file.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{file.as_posix()}"


def feature_hash(parts: dict[str, pd.DataFrame], config: PipelineConfig) -> tuple[str, int]:
    """``(hash, n_features)`` of the model columns of the train split."""
    x_train, _ = select_model_columns(parts[config.split.train_name], config.preprocess)
    columns = list(x_train.columns)
    return short_hash(columns), len(columns)


# ------------------------------------------------------------------- objective
def _tuner(model_type: str, selection_metric: str, **kwargs: Any) -> StableTuner:
    """A ``StableTuner`` reading this project's trial columns (cutoff spread, number of cutoffs)."""
    kwargs.setdefault("n_trials", 1)
    return StableTuner(
        SEARCH_RANGES[model_type],
        metric=selection_metric,
        higher_is_better=HIGHER_IS_BETTER[selection_metric],
        std_col="val_cutoff_std",
        n_groups_col="n_val_cutoffs",
        **kwargs,
    )


def suggest_params(trial: Any, model_type: str) -> dict[str, Any]:
    """Draw one parameter set for ``model_type`` from ``SEARCH_RANGES``."""
    return _tuner(model_type, "roc_auc").suggest(trial)


def _finite(value: float) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


def make_fit_score(parts: dict[str, pd.DataFrame], config: PipelineConfig, selection_metric: str):
    """``(fit_fn, score_fn)`` for ``StableTuner``: fit on ``train`` with early stopping on ``val``,
    score on ``val`` overall and per cutoff (``val_cutoff_std``)."""
    sc = config.split
    train, val = parts[sc.train_name], parts[sc.val_name]

    def fit_fn(params: dict[str, Any]) -> Any:
        return fit_by_type(train, val, _with_model_params(config, params))

    def score_fn(model: Any) -> tuple[float, dict[str, Any]]:
        proba = predict_proba(model, val)
        metrics = evaluate(val, proba, config.evaluation).metrics
        per_cutoff = evaluate_by_cutoff(val, proba, config.evaluation)[selection_metric].dropna()
        attrs: dict[str, Any] = {
            "best_iteration": int(model.best_iteration),
            "n_val_cutoffs": len(per_cutoff),
            "val_cutoff_std": (
                _finite(float(per_cutoff.std(ddof=1))) if len(per_cutoff) > 1 else None
            ),
        }
        for name in HIGHER_IS_BETTER:
            attrs[f"val_{name}"] = _finite(float(metrics[name]))
        return float(metrics[selection_metric]), attrs

    return fit_fn, score_fn


def make_objective(parts: dict[str, pd.DataFrame], config: PipelineConfig, selection_metric: str):
    """Objective: fit on ``train``, early-stop on ``val``, return the ``val`` metric."""
    tuner = _tuner(config.model_type, selection_metric)
    fit_fn, score_fn = make_fit_score(parts, config, selection_metric)

    def objective(trial: Any) -> float:
        params = tuner.suggest(trial)
        t_fit = time.perf_counter()
        model = fit_fn(params)
        fit_seconds = time.perf_counter() - t_fit
        value, attrs = score_fn(model)
        trial.set_user_attr("fit_seconds", round(fit_seconds, 3))
        for key, attr in attrs.items():
            trial.set_user_attr(key, attr)
        return value

    return objective


# ------------------------------------------------------------------------ study
@dataclass(frozen=True, slots=True)
class StudyResult:
    """State of one study after ``run_study`` (``n_new == 0`` when it was already complete)."""

    name: str
    model_type: str
    sampler: str
    selection_metric: str
    n_target: int
    n_new: int
    n_own: int  # completed trials produced by this sampler (excludes warm-start copies)
    n_warm_start: int
    n_stale_running: int  # trials left RUNNING by an interrupted session; ignored
    table: pd.DataFrame
    info: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0


def study_table(study: Any, selection_metric: str) -> pd.DataFrame:
    """Completed trials, best first, with a ``rank`` column."""
    tuner = _tuner("lightgbm", selection_metric)
    tuner.study = study
    return tuner.table()


def run_study(
    parts: dict[str, pd.DataFrame],
    config: PipelineConfig,
    storage: str,
    sampler: str,
    n_trials: int,
    *,
    seed: int = 42,
    selection_metric: str = "roc_auc",
    dataset_name: str = DATASET_NAME,
    verbose: bool = True,
) -> StudyResult:
    """Run the trials still missing for one (model, sampler, feature set) study.

    ``n_trials`` is the target number of trials of this sampler. A study that already has them is
    returned untouched. For ``sampler="tpe"`` the matching random study must exist; its completed
    trials are copied in first, and TPE then adds ``n_trials`` trials of its own.
    """
    _optuna()
    if selection_metric not in HIGHER_IS_BETTER:
        raise TuningError(f"selection_metric phải thuộc {tuple(HIGHER_IS_BETTER)}")
    if n_trials < 1:
        raise TuningError("n_trials phải >= 1")
    model_type = config.model_type
    features_hash, n_features = feature_hash(parts, config)
    name = study_name(model_type, sampler, features_hash)
    tuner = _tuner(
        model_type,
        selection_metric,
        n_trials=n_trials,
        seed=seed,
        sampler=sampler,
        storage=storage,
        study_name=name,
    )
    try:
        tuner.open()
    except TunerError as exc:
        raise TuningError(f"Study {name}: {exc} (đổi selection_metric cần study mới)") from exc

    if sampler == "tpe":
        random_name = study_name(model_type, "random", features_hash)
        try:
            tuner.warm_start_from(random_name)
        except TunerError as exc:
            raise TuningError(f"Chưa có study random {random_name}; hãy chạy random trước") from exc

    sc = config.split
    tuner.set_info(
        {
            "dataset_name": dataset_name,
            "model_type": model_type,
            "sampler": sampler,
            "selection_metric": selection_metric,
            "features_hash": features_hash,
            "n_features": n_features,
            "train_end_cutoff": sc.train_end_cutoff,
            "val_end_cutoff": sc.val_end_cutoff,
            "seed": seed,
            "n_trials_target": n_trials,
        }
    )

    def _print(_: Any, trial: Any) -> None:
        if verbose:
            attrs = trial.user_attrs
            print(
                f"[{sampler} {len(tuner.own_trials())}/{n_trials}] {selection_metric}={trial.value:.4f} "
                f"trees={attrs.get('best_iteration')} {attrs.get('fit_seconds')}s {trial.params}"
            )

    fit_fn, score_fn = make_fit_score(parts, config, selection_metric)
    table = tuner.run(fit_fn, score_fn, callback=_print)
    return StudyResult(
        name=name,
        model_type=model_type,
        sampler=sampler,
        selection_metric=selection_metric,
        n_target=n_trials,
        n_new=tuner.n_new,
        n_own=len(tuner.own_trials()),
        n_warm_start=tuner.n_warm_start,
        n_stale_running=tuner.n_stale_running,
        table=table,
        info=dict(tuner.study.user_attrs),
        seconds=tuner.seconds,
    )


# ----------------------------------------------------------------------- report
def report_study(result: StudyResult, top: int = 10) -> pd.DataFrame:
    """Print the study summary and return its top trials (same for a fresh run and a re-read)."""
    info = result.info
    state = f"đã chạy thêm {result.n_new} trial" if result.n_new else "đã đủ trial, không chạy lại"
    print(
        f"{result.name}: {state} | dataset={info.get('dataset_name')} | "
        f"feature={info.get('n_features')} (hash {info.get('features_hash')}) | "
        f"metric={result.selection_metric} | trial riêng={result.n_own}/{result.n_target}"
        + (f" | kế thừa từ random={result.n_warm_start}" if result.n_warm_start else "")
    )
    if result.n_stale_running:
        print(f"  Bỏ qua {result.n_stale_running} trial RUNNING dở dang từ phiên trước.")
    if result.table.empty:
        return result.table
    best = result.table.iloc[0]
    print(f"  Tốt nhất: {result.selection_metric}={best['value']:.4f} (trial {int(best['trial'])})")
    return result.table.head(top)


def params_from_row(row: pd.Series, model_type: str) -> dict[str, Any]:
    """Hyperparameters of one trial row, cast to the types the model config expects."""
    return _tuner(model_type, "roc_auc").params_of(row)


def params_from_manifest(manifest: dict[str, Any], model_type: str) -> dict[str, Any]:
    """Tuned hyperparameters stored in a registry manifest (the searched ones only)."""
    stored = manifest["train_config"]["config"][_CONFIG_FIELDS[model_type]]
    return {name: stored[name] for name in SEARCH_RANGES[model_type]}


def best_params(result: StudyResult) -> dict[str, Any]:
    """Parameters of the best trial of ``result``."""
    if result.table.empty:
        raise TuningError("Study chưa có trial hoàn thành")
    return params_from_row(result.table.iloc[0], result.model_type)


def config_with_params(config: PipelineConfig, params: dict[str, Any]) -> PipelineConfig:
    """``config`` with ``params`` applied to its active model."""
    return _with_model_params(config, params)


# --------------------------------------------------------------------- selection
def select_top_trials(
    table: pd.DataFrame,
    model_type: str,
    selection_metric: str,
    k: int = 5,
    instability_factor: float = 2.0,
    rel_tol: float = 0.05,
) -> pd.DataFrame:
    """Top-``k`` trials by ``val`` score after two filters.

    * unstable: ``val_cutoff_std`` above ``instability_factor`` x the median std is dropped;
    * near-duplicate: a trial whose every parameter is within ``rel_tol`` (relative) of an already
      kept trial is dropped.
    Ties on the score go to fewer trees. ``StableTuner.select`` gives the decision for every trial
    together with its reason.
    """
    if table.empty:
        return table
    tuner = _tuner(
        model_type, selection_metric, k=k, instability_factor=instability_factor, rel_tol=rel_tol
    )
    marked = tuner.select(table)
    kept = marked[marked["status"] == "kept"].drop(columns=["status", "reason", "kept_rank"])
    out = pd.DataFrame([row for _, row in kept.iterrows()]).reset_index(drop=True)
    if not out.empty:
        out["rank"] = np.arange(1, len(out) + 1)
    return out


def pick_one_se(table: pd.DataFrame, selection_metric: str) -> pd.Series:
    """Simplest trial (fewest trees) whose score is within one standard error of the best.

    The standard error is the best trial's ``val_cutoff_std`` / sqrt(``n_val_cutoffs``); with no
    spread information the best trial itself is returned.
    """
    if table.empty:
        raise TuningError("Bảng trial rỗng")
    return _tuner("lightgbm", selection_metric).pick(table)
