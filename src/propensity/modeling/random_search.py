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

import re
from dataclasses import dataclass, replace
from math import prod
from typing import Any


from propensity.config.modeling import MODEL_TYPES, PipelineConfig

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


# ------------------------------------------------------------------- sampling
def _with_model_params(config: PipelineConfig, params: dict[str, Any]) -> PipelineConfig:
    """``config`` with ``params`` applied to the active algorithm's hyperparameter config."""
    field_name = _CONFIG_FIELDS[config.model_type]
    return replace(config, **{field_name: replace(config.active_model_config, **params)})


# --------------------------------------------------------------------- search
# --------------------------------------------------------------------- saving
