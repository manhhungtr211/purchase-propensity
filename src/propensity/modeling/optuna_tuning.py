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
from propensity.modeling.registry import short_hash
from propensity.modeling.random_search import (
    _CONFIG_FIELDS,
    HIGHER_IS_BETTER,
    TuningError,
    _with_model_params,
)

DATASET_NAME = "dunnhumby_complete_journey"
SAMPLERS = ("random", "tpe")
WARM_START_KEY = "warm_start"

# (kind, low, high): "int", "float" or "log" (log-uniform float)
SEARCH_RANGES: dict[str, dict[str, tuple[str, float, float]]] = {
    "lightgbm": {
        "num_leaves": ("int", 8, 128),
        "learning_rate": ("log", 0.02, 0.2),
        "min_child_samples": ("int", 20, 500),
        "subsample": ("float", 0.5, 1.0),
        "colsample_bytree": ("float", 0.5, 1.0),
        "reg_lambda": ("log", 1e-3, 50.0),
    },
    "xgboost": {
        "max_depth": ("int", 3, 10),
        "learning_rate": ("log", 0.02, 0.2),
        "min_child_weight": ("log", 0.5, 50.0),
        "subsample": ("float", 0.5, 1.0),
        "colsample_bytree": ("float", 0.5, 1.0),
        "reg_lambda": ("log", 0.1, 50.0),
    },
    "catboost": {
        "depth": ("int", 4, 10),
        "learning_rate": ("log", 0.02, 0.2),
        "l2_leaf_reg": ("log", 1.0, 50.0),
        "rsm": ("float", 0.5, 1.0),
        "random_strength": ("float", 0.1, 5.0),
    },
}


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
def suggest_params(trial: Any, model_type: str) -> dict[str, Any]:
    """Draw one parameter set for ``model_type`` from ``SEARCH_RANGES``."""
    params: dict[str, Any] = {}
    for name, (kind, low, high) in SEARCH_RANGES[model_type].items():
        if kind == "int":
            params[name] = trial.suggest_int(name, int(low), int(high))
        elif kind == "log":
            params[name] = trial.suggest_float(name, low, high, log=True)
        else:
            params[name] = trial.suggest_float(name, low, high)
    return params


def _finite(value: float) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


def make_objective(parts: dict[str, pd.DataFrame], config: PipelineConfig, selection_metric: str):
    """Objective: fit on ``train``, early-stop on ``val``, return the ``val`` metric."""
    sc = config.split
    train, val = parts[sc.train_name], parts[sc.val_name]

    def objective(trial: Any) -> float:
        params = suggest_params(trial, config.model_type)
        trial_config = _with_model_params(config, params)
        t_fit = time.perf_counter()
        model = fit_by_type(train, val, trial_config)
        fit_seconds = time.perf_counter() - t_fit
        proba = predict_proba(model, val)
        metrics = evaluate(val, proba, config.evaluation).metrics
        per_cutoff = evaluate_by_cutoff(val, proba, config.evaluation)[selection_metric].dropna()
        trial.set_user_attr("best_iteration", int(model.best_iteration))
        trial.set_user_attr("fit_seconds", round(fit_seconds, 3))
        trial.set_user_attr("n_val_cutoffs", int(len(per_cutoff)))
        trial.set_user_attr(
            "val_cutoff_std", _finite(float(per_cutoff.std(ddof=1))) if len(per_cutoff) > 1 else None
        )
        for name in HIGHER_IS_BETTER:
            trial.set_user_attr(f"val_{name}", _finite(float(metrics[name])))
        return float(metrics[selection_metric])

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


def _is_complete(trial: Any) -> bool:
    return trial.state.name == "COMPLETE"


def _own(trials: list[Any]) -> list[Any]:
    return [t for t in trials if _is_complete(t) and not t.user_attrs.get(WARM_START_KEY)]


def study_table(study: Any, selection_metric: str) -> pd.DataFrame:
    """Completed trials, best first, with a ``rank`` column."""
    rows = []
    for trial in study.trials:
        if not _is_complete(trial):
            continue
        row = {"trial": trial.number, "value": trial.value}
        row.update(trial.params)
        row.update(trial.user_attrs)
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    if WARM_START_KEY not in table:
        table[WARM_START_KEY] = False
    table[WARM_START_KEY] = table[WARM_START_KEY].fillna(False).astype(bool)
    table = table.sort_values(
        ["value", "trial"],
        ascending=[not HIGHER_IS_BETTER[selection_metric], True],
        kind="mergesort",
        ignore_index=True,
    )
    table.insert(1, "rank", np.arange(1, len(table) + 1))
    return table


def _copy_random_history(tpe_study: Any, random_study: Any) -> int:
    """Add the completed random trials to ``tpe_study`` once; returns how many were copied."""
    optuna = _optuna()
    if any(t.user_attrs.get(WARM_START_KEY) for t in tpe_study.trials):
        return 0
    copies = [
        optuna.trial.create_trial(
            params=t.params,
            distributions=t.distributions,
            value=t.value,
            user_attrs={**t.user_attrs, WARM_START_KEY: True},
            state=optuna.trial.TrialState.COMPLETE,
        )
        for t in random_study.trials
        if _is_complete(t)
    ]
    tpe_study.add_trials(copies)
    return len(copies)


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
    optuna = _optuna()
    if selection_metric not in HIGHER_IS_BETTER:
        raise TuningError(f"selection_metric phải thuộc {tuple(HIGHER_IS_BETTER)}")
    if n_trials < 1:
        raise TuningError("n_trials phải >= 1")
    model_type = config.model_type
    features_hash, n_features = feature_hash(parts, config)
    name = study_name(model_type, sampler, features_hash)
    direction = "maximize" if HIGHER_IS_BETTER[selection_metric] else "minimize"
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(
        study_name=name,
        storage=storage,
        direction=direction,
        sampler=optuna.samplers.RandomSampler(seed=seed),
        load_if_exists=True,
    )
    previous_metric = study.user_attrs.get("selection_metric")
    if previous_metric not in (None, selection_metric):
        raise TuningError(f"Study {name} đã chạy với metric {previous_metric!r}, không phải {selection_metric!r}")

    n_warm = 0
    if sampler == "tpe":
        random_name = study_name(model_type, "random", features_hash)
        try:
            random_study = optuna.load_study(study_name=random_name, storage=storage)
        except KeyError as exc:
            raise TuningError(f"Chưa có study random {random_name}; hãy chạy random trước") from exc
        n_warm = _copy_random_history(study, random_study)

    sc = config.split
    for key, value in {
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
    }.items():
        study.set_user_attr(key, value)

    done = len(_own(study.trials))
    n_new = max(0, n_trials - done)
    t_start = time.perf_counter()
    if n_new:
        # a resumed session must not replay the random sequence it already used
        offset = seed + done
        study.sampler = (
            optuna.samplers.RandomSampler(seed=offset)
            if sampler == "random"
            else optuna.samplers.TPESampler(seed=offset, n_startup_trials=10)
        )

        def _print(_: Any, trial: Any) -> None:
            if verbose:
                attrs = trial.user_attrs
                print(
                    f"[{sampler} {len(_own(_.trials))}/{n_trials}] {selection_metric}={trial.value:.4f} "
                    f"trees={attrs.get('best_iteration')} {attrs.get('fit_seconds')}s {trial.params}"
                )

        study.optimize(
            make_objective(parts, config, selection_metric),
            n_trials=n_new,
            callbacks=[_print],
            catch=(),
        )

    trials = study.trials
    return StudyResult(
        name=name,
        model_type=model_type,
        sampler=sampler,
        selection_metric=selection_metric,
        n_target=n_trials,
        n_new=n_new,
        n_own=len(_own(trials)),
        n_warm_start=sum(1 for t in trials if t.user_attrs.get(WARM_START_KEY)),
        n_stale_running=sum(1 for t in trials if t.state.name == "RUNNING"),
        table=study_table(study, selection_metric),
        info=dict(study.user_attrs),
        seconds=round(time.perf_counter() - t_start, 3),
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
    out: dict[str, Any] = {}
    for name, (kind, _, _) in SEARCH_RANGES[model_type].items():
        out[name] = int(row[name]) if kind == "int" else float(row[name])
    return out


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
def _param_names(table: pd.DataFrame, model_type: str) -> list[str]:
    return [n for n in SEARCH_RANGES[model_type] if n in table.columns]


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
    Ties on the score go to fewer trees.
    """
    if table.empty:
        return table
    ascending = not HIGHER_IS_BETTER[selection_metric]
    ordered = table.sort_values(
        ["value", "best_iteration"], ascending=[ascending, True], kind="mergesort"
    )
    std = ordered["val_cutoff_std"].astype("float64")
    median = std.median()
    if pd.notna(median) and median > 0:
        ordered = ordered[~(std > instability_factor * median)]

    names = _param_names(ordered, model_type)
    kept: list[pd.Series] = []
    for _, row in ordered.iterrows():
        duplicate = any(
            all(
                abs(float(row[n]) - float(other[n]))
                <= rel_tol * max(abs(float(row[n])), abs(float(other[n])), 1e-12)
                for n in names
            )
            for other in kept
        )
        if not duplicate:
            kept.append(row)
        if len(kept) == k:
            break
    out = pd.DataFrame(kept).reset_index(drop=True)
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
    higher = HIGHER_IS_BETTER[selection_metric]
    ordered = table.sort_values("value", ascending=not higher, kind="mergesort")
    best = ordered.iloc[0]
    std, n = best.get("val_cutoff_std"), best.get("n_val_cutoffs")
    if std is None or pd.isna(std) or not n:
        return best
    margin = float(std) / math.sqrt(float(n))
    threshold = best["value"] - margin if higher else best["value"] + margin
    close = ordered[ordered["value"] >= threshold] if higher else ordered[ordered["value"] <= threshold]
    return close.sort_values(["best_iteration", "fit_seconds"], kind="mergesort").iloc[0]
