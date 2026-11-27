"""Hyperparameter search for LightGBM, XGBoost and CatBoost.

``run_tuning`` fits every sampled parameter combination on ``train``, stops early on ``val`` and
scores it on ``val``. The ``test`` split is never passed in, so it cannot influence the choice.
Features and labels are built once by the caller (``build_split_parts``) and reused by every trial.

``sample_trials`` draws ``n_trials`` combinations from the grid without replacement (the whole grid
when ``n_trials`` reaches its size), reproducibly from ``seed``. ``save_tuning`` writes the trial table
and the search settings to ``<root>/t001.csv`` / ``t001.json``. The best parameters then go through
``run_training_pipeline`` and ``save_run`` to become one registered version.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field, replace
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from propensity.modeling.boosters import fit_by_type
from propensity.modeling.config import MODEL_TYPES, PipelineConfig
from propensity.modeling.model import evaluate, predict_proba

_CONFIG_FIELDS = {"lightgbm": "model", "xgboost": "xgboost", "catboost": "catboost"}
HIGHER_IS_BETTER = {
    "roc_auc": True,
    "pr_auc": True,
    "precision_top": True,
    "lift_top": True,
    "log_loss": False,
    "brier": False,
}
_ID_RE = re.compile(r"^t(\d+)\.json$")


class TuningError(ValueError):
    """Raised when a search space or tuning request is invalid."""


@dataclass(frozen=True, slots=True)
class TuningSpace:
    """Candidate values per hyperparameter of one algorithm (a grid, sampled by ``sample_trials``)."""

    model_type: str
    values: dict[str, tuple[Any, ...]]

    def __post_init__(self) -> None:
        if self.model_type not in MODEL_TYPES:
            raise TuningError(f"model_type phải thuộc {MODEL_TYPES}")
        if not self.values:
            raise TuningError("values không được rỗng")
        for name, options in self.values.items():
            if not options or len(set(options)) != len(options):
                raise TuningError(f"{name}: danh sách giá trị phải khác rỗng và không trùng")

    @property
    def size(self) -> int:
        """Number of combinations in the full grid."""
        return prod(len(v) for v in self.values.values())


DEFAULT_SPACES: dict[str, TuningSpace] = {
    "lightgbm": TuningSpace(
        "lightgbm",
        {
            "num_leaves": (15, 31, 63),
            "learning_rate": (0.03, 0.05, 0.1),
            "min_child_samples": (50, 100, 300),
            "subsample": (0.6, 0.8, 1.0),
            "colsample_bytree": (0.6, 0.8, 1.0),
            "reg_lambda": (0.0, 1.0, 10.0),
        },
    ),
    "xgboost": TuningSpace(
        "xgboost",
        {
            "max_depth": (4, 6, 8),
            "learning_rate": (0.03, 0.05, 0.1),
            "min_child_weight": (1.0, 5.0, 20.0),
            "subsample": (0.6, 0.8, 1.0),
            "colsample_bytree": (0.6, 0.8, 1.0),
            "reg_lambda": (1.0, 5.0, 20.0),
        },
    ),
    "catboost": TuningSpace(
        "catboost",
        {
            "depth": (4, 6, 8),
            "learning_rate": (0.03, 0.05, 0.1),
            "l2_leaf_reg": (1.0, 5.0, 20.0),
            "rsm": (0.6, 0.8, 1.0),
            "random_strength": (0.5, 1.0, 2.0),
        },
    ),
}


@dataclass(frozen=True, slots=True)
class TuningResult:
    """Outcome of one search: every trial, the winner and the settings that produced them."""

    model_type: str
    selection_metric: str
    seed: int
    n_trials: int
    grid_size: int
    space: dict[str, tuple[Any, ...]]
    table: pd.DataFrame  # one row per trial, best first
    best_params: dict[str, Any]
    best_config: PipelineConfig  # the input config with ``best_params`` applied
    timings: dict[str, float] = field(default_factory=dict)


# ------------------------------------------------------------------- sampling
def sample_trials(space: TuningSpace, n_trials: int, seed: int = 42) -> list[dict[str, Any]]:
    """Parameter dicts for ``n_trials`` distinct grid points (all of them if the grid is smaller)."""
    if n_trials < 1:
        raise TuningError("n_trials phải >= 1")
    total = space.size
    if n_trials >= total:
        picks = list(range(total))
    else:
        picks = sorted(
            int(i) for i in np.random.default_rng(seed).choice(total, size=n_trials, replace=False)
        )
    trials: list[dict[str, Any]] = []
    for index in picks:
        rest = index
        params: dict[str, Any] = {}
        for name, options in space.values.items():
            rest, k = divmod(rest, len(options))
            params[name] = options[k]
        trials.append(params)
    return trials


def _with_model_params(config: PipelineConfig, params: dict[str, Any]) -> PipelineConfig:
    """``config`` with ``params`` applied to the active algorithm's hyperparameter config."""
    field_name = _CONFIG_FIELDS[config.model_type]
    return replace(config, **{field_name: replace(config.active_model_config, **params)})


# --------------------------------------------------------------------- search
def run_tuning(
    parts: dict[str, pd.DataFrame],
    config: PipelineConfig,
    space: TuningSpace | None = None,
    n_trials: int = 40,
    seed: int = 42,
    selection_metric: str = "roc_auc",
    verbose: bool = True,
) -> TuningResult:
    """Search the hyperparameters of ``config.model_type`` and rank the trials on ``val``.

    ``parts`` maps split name to rows (as returned by ``build_split_parts``); only ``train`` and
    ``val`` are read. ``selection_metric`` is one of ``HIGHER_IS_BETTER``.
    """
    if selection_metric not in HIGHER_IS_BETTER:
        raise TuningError(f"selection_metric phải thuộc {tuple(HIGHER_IS_BETTER)}")
    space = space or DEFAULT_SPACES[config.model_type]
    if space.model_type != config.model_type:
        raise TuningError(
            f"Không gian tìm kiếm cho {space.model_type!r} nhưng config dùng {config.model_type!r}"
        )
    base = config.active_model_config
    unknown = [name for name in space.values if not hasattr(base, name)]
    if unknown:
        raise TuningError(f"Tham số không có trong cấu hình {config.model_type}: {unknown}")

    sc = config.split
    train, val = parts[sc.train_name], parts[sc.val_name]
    trials = sample_trials(space, n_trials, seed)

    t_start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for number, params in enumerate(trials, start=1):
        trial_config = _with_model_params(config, params)
        t_fit = time.perf_counter()
        model = fit_by_type(train, val, trial_config)
        fit_seconds = time.perf_counter() - t_fit
        metrics = evaluate(val, predict_proba(model, val), config.evaluation).metrics
        rows.append(
            {
                "trial": number,
                **params,
                "best_iteration": model.best_iteration,
                "fit_seconds": round(fit_seconds, 3),
                **{f"val_{name}": metrics[name] for name in HIGHER_IS_BETTER},
            }
        )
        if verbose:
            print(
                f"[{number}/{len(trials)}] {selection_metric}={metrics[selection_metric]:.4f} "
                f"trees={model.best_iteration} {fit_seconds:.1f}s {params}"
            )

    column = f"val_{selection_metric}"
    table = (
        pd.DataFrame(rows)
        .sort_values(
            [column, "trial"],
            ascending=[not HIGHER_IS_BETTER[selection_metric], True],
            kind="mergesort",
            ignore_index=True,
        )
    )
    table.insert(1, "rank", np.arange(1, len(table) + 1))
    best_params = {
        name: getattr(table.loc[0, name], "item", lambda v=table.loc[0, name]: v)()
        for name in space.values
    }
    return TuningResult(
        model_type=config.model_type,
        selection_metric=selection_metric,
        seed=seed,
        n_trials=len(trials),
        grid_size=space.size,
        space=dict(space.values),
        table=table,
        best_params=best_params,
        best_config=_with_model_params(config, best_params),
        timings={"tuning_seconds": round(time.perf_counter() - t_start, 3)},
    )


# --------------------------------------------------------------------- saving
def next_tuning_id(root: str | Path) -> str:
    """Next free tuning id (``t001``, ``t002``, ...)."""
    base = Path(root)
    found = [int(m.group(1)) for p in base.glob("t*.json") if (m := _ID_RE.match(p.name))]
    return f"t{(max(found) + 1 if found else 1):03d}"


def save_tuning(result: TuningResult, root: str | Path, note: str = "") -> tuple[str, Path]:
    """Write ``<root>/<id>.csv`` (all trials) and ``<root>/<id>.json`` (settings and winner)."""
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    tuning_id = next_tuning_id(base)
    csv_path = base / f"{tuning_id}.csv"
    result.table.to_csv(csv_path, index=False)
    (base / f"{tuning_id}.json").write_text(
        json.dumps(
            {
                "tuning_id": tuning_id,
                "note": note.strip(),
                "model_type": result.model_type,
                "selection_metric": result.selection_metric,
                "seed": result.seed,
                "n_trials": result.n_trials,
                "grid_size": result.grid_size,
                "space": {k: list(v) for k, v in result.space.items()},
                "best_params": result.best_params,
                "best_val_metric": float(result.table.loc[0, f"val_{result.selection_metric}"]),
                "timings": result.timings,
                "config": asdict(result.best_config),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return tuning_id, csv_path

