"""Rule baselines that ML models must beat: Recency (R), Frequency (F) and R x F.

A rule learns nothing but the observed return rate per group, fitted on the ``train`` split only:

* ``"r"``   - groups are recency bands (days since the last purchase before the cutoff).
* ``"f"``   - groups are frequency bands (train quantiles of purchase days per week).
* ``"rxf"`` - groups are the cells of recency band x frequency band.

``y_prob`` of a row is the train return rate of its group, so it works both as the ranking score
and as the probability for log loss, Brier and calibration. A cell with fewer than
``min_cell_rows`` train rows falls back to its recency band (R x F) or to the overall train rate.
Rows with a missing recency / frequency form their own group.

``run_rule_baselines`` builds the features once and evaluates the chosen rules on the same splits and
with the same metrics as ``run_training_pipeline``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from propensity.data.loader import HouseholdTables
from propensity.config.modeling import (
    ModelingConfigError,
    PipelineConfig,
    pipeline_config,
)
from propensity.modeling.pipeline import (
    _describe_data,
    build_split_parts,
    evaluate_parts,
)

RuleKind = Literal["r", "f", "rxf"]
RULE_KINDS: tuple[str, ...] = ("r", "f", "rxf")
_MISSING = -1


class RuleError(ValueError):
    """Raised when a rule is configured or applied incorrectly."""


@dataclass(frozen=True, slots=True)
class RuleConfig:
    """Columns and grouping thresholds of a rule baseline.

    Recency band ``i`` holds values ``<= recency_edges[i]`` (and above the previous edge); the last
    band holds everything above the final edge. Frequency edges are quantiles of the train data.
    """

    kind: RuleKind = "rxf"
    recency_col: str = "recency_c"
    frequency_col: str = "F_c"
    recency_edges: tuple[float, ...] = (1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180)
    n_frequency_bins: int = 5
    min_cell_rows: int = 30

    def __post_init__(self) -> None:
        if self.kind not in RULE_KINDS:
            raise ModelingConfigError(f"kind phải thuộc {RULE_KINDS}")
        if not self.recency_col.strip() or not self.frequency_col.strip():
            raise ModelingConfigError("Tên cột recency / frequency không được rỗng")
        if self.recency_col == self.frequency_col:
            raise ModelingConfigError("Cột recency và frequency không được trùng nhau")
        if not self.recency_edges or list(self.recency_edges) != sorted(set(self.recency_edges)):
            raise ModelingConfigError("recency_edges phải khác rỗng, tăng dần và không trùng")
        if self.n_frequency_bins < 2:
            raise ModelingConfigError("n_frequency_bins phải >= 2")
        if self.min_cell_rows < 1:
            raise ModelingConfigError("min_cell_rows phải >= 1")


@dataclass(frozen=True, slots=True)
class RuleModel:
    """A fitted rule: band edges and the train return rate of every group."""

    config: RuleConfig
    frequency_edges: tuple[float, ...]
    overall_rate: float
    rates: pd.DataFrame  # columns: r_band, f_band, n, n_pos, rate (f_band/r_band -1 when unused)

    @property
    def feature_columns(self) -> tuple[str, ...]:
        cols = {"r": (self.config.recency_col,), "f": (self.config.frequency_col,)}
        return cols.get(self.config.kind, (self.config.recency_col, self.config.frequency_col))


@dataclass(frozen=True, slots=True)
class RuleResult:
    """Everything produced by evaluating one rule."""

    rule: RuleModel
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    calibration: pd.DataFrame
    gains: pd.DataFrame
    metrics_by_cutoff: pd.DataFrame
    split_summary: pd.DataFrame
    config: PipelineConfig | None = None
    data_info: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)


# ------------------------------------------------------------------- banding
def _bands(values: pd.Series, edges: tuple[float, ...]) -> np.ndarray:
    """Band index per value (``_MISSING`` for NaN); band ``i`` is ``(edges[i-1], edges[i]]``."""
    v = values.to_numpy(dtype="float64")
    out = np.searchsorted(np.asarray(edges, dtype="float64"), v, side="left").astype("int64")
    out[np.isnan(v)] = _MISSING
    return out


def _check_columns(frame: pd.DataFrame, columns: tuple[str, ...], target: str | None) -> None:
    needed = [*columns, *([target] if target else [])]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise RuleError(f"Bảng thiếu cột: {missing}")
    if frame.empty:
        raise RuleError("Bảng rỗng")


def _used(kind: str) -> tuple[bool, bool]:
    return kind in ("r", "rxf"), kind in ("f", "rxf")


def _band_frame(
    frame: pd.DataFrame, config: RuleConfig, frequency_edges: tuple[float, ...]
) -> pd.DataFrame:
    use_r, use_f = _used(config.kind)
    return pd.DataFrame(
        {
            "r_band": _bands(frame[config.recency_col], config.recency_edges) if use_r else -1,
            "f_band": _bands(frame[config.frequency_col], frequency_edges) if use_f else -1,
        },
        index=frame.index,
    )


# ----------------------------------------------------------------- fit / predict
def fit_rule(train: pd.DataFrame, config: RuleConfig, target_col: str = "target") -> RuleModel:
    """Learn the return rate of every group from the ``train`` split only."""
    probe = RuleModel(config, (), 0.0, pd.DataFrame())
    _check_columns(train, probe.feature_columns, target_col)
    y = train[target_col]
    if y.isna().any() or not y.isin((0, 1)).all():
        raise RuleError(f"Cột nhãn {target_col!r} chỉ được nhận giá trị 0 hoặc 1")

    use_f = _used(config.kind)[1]
    frequency_edges: tuple[float, ...] = ()
    if use_f:
        quantiles = np.linspace(0, 1, config.n_frequency_bins + 1)[1:-1]
        edges = train[config.frequency_col].quantile(quantiles).dropna().unique()
        frequency_edges = tuple(float(e) for e in np.sort(edges))

    bands = _band_frame(train, config, frequency_edges)
    rates = (
        bands.assign(y=y.to_numpy())
        .groupby(["r_band", "f_band"])
        .agg(n=("y", "size"), n_pos=("y", "sum"))
        .reset_index()
    )
    rates["rate"] = rates["n_pos"] / rates["n"]
    return RuleModel(config, frequency_edges, float(y.mean()), rates)


def predict_rule(rule: RuleModel, frame: pd.DataFrame) -> pd.Series:
    """Return rate of each row's group (same index as ``frame``), in ``[0, 1]``."""
    _check_columns(frame, rule.feature_columns, None)
    cfg = rule.config
    bands = _band_frame(frame, cfg, rule.frequency_edges)

    table = rule.rates
    reliable = table[table["n"] >= cfg.min_cell_rows]
    cell_rate = bands.merge(
        reliable[["r_band", "f_band", "rate"]], on=["r_band", "f_band"], how="left"
    )["rate"].to_numpy()

    if cfg.kind == "rxf":
        r_only = table.groupby("r_band").agg(n=("n", "sum"), n_pos=("n_pos", "sum"))
        r_only = r_only[r_only["n"] >= cfg.min_cell_rows]
        r_rate = (r_only["n_pos"] / r_only["n"]).rename("r_rate")
        fallback = bands["r_band"].map(r_rate).to_numpy()
        cell_rate = np.where(np.isnan(cell_rate), fallback, cell_rate)

    cell_rate = np.where(np.isnan(cell_rate), rule.overall_rate, cell_rate)
    return pd.Series(cell_rate, index=frame.index, name="y_prob")


# ------------------------------------------------------------------- pipeline
def run_rule_baselines(
    baskets_df: pd.DataFrame,
    household_day_df: pd.DataFrame,
    kinds: tuple[RuleKind, ...] = ("r", "f", "rxf"),
    rule_config: RuleConfig | None = None,
    config: PipelineConfig = pipeline_config,
    household_tables: HouseholdTables | None = None,
) -> dict[str, RuleResult]:
    """Fit and evaluate rules on the same temporal split as ``run_training_pipeline``.

    Features and labels are built once. Returns ``{kind: RuleResult}``; ``rule_config`` supplies the
    columns and thresholds (its ``kind`` is replaced by each entry of ``kinds``).
    """
    if not kinds or any(k not in RULE_KINDS for k in kinds) or len(set(kinds)) != len(kinds):
        raise RuleError(f"kinds phải là tập con không trùng của {RULE_KINDS}")
    base = rule_config or RuleConfig()
    sc = config.split

    t_start = time.perf_counter()
    parts, split_summary, frame, extractor = build_split_parts(
        baskets_df, household_day_df, config, household_tables
    )
    data_info = _describe_data(baskets_df, household_day_df, frame, household_tables, extractor.config)
    t_features = time.perf_counter()

    results: dict[str, RuleResult] = {}
    for kind in kinds:
        t_rule = time.perf_counter()
        rule = fit_rule(parts[sc.train_name], replace(base, kind=kind), sc.target_col)
        tables = evaluate_parts(parts, lambda part, r=rule: predict_rule(r, part), config)
        elapsed = time.perf_counter() - t_rule + (t_features - t_start)
        results[kind] = RuleResult(
            rule=rule,
            predictions=tables["predictions"],
            metrics=tables["metrics"],
            calibration=tables["calibration"],
            gains=tables["gains"],
            metrics_by_cutoff=tables["metrics_by_cutoff"],
            split_summary=split_summary,
            config=config,
            data_info=data_info,
            timings={"pipeline_seconds": round(elapsed, 3)},
        )
    return results


def save_rule_result(result: RuleResult, out_dir: str | Path) -> dict[str, Path]:
    """Write the rule definition, predictions and metric tables into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "rule": out / "rule.json",
        "predictions": out / "predictions.parquet",
        "metrics": out / "metrics.csv",
        "calibration": out / "calibration.csv",
        "gains": out / "gains.csv",
        "metrics_by_cutoff": out / "metrics_by_cutoff.csv",
        "split_summary": out / "split_summary.csv",
    }
    rule = result.rule
    paths["rule"].write_text(
        json.dumps(
            {
                "config": asdict(rule.config),
                "frequency_edges": list(rule.frequency_edges),
                "overall_rate": rule.overall_rate,
                "rates": rule.rates.to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    result.predictions.to_parquet(paths["predictions"], index=False)
    for name in ("metrics", "calibration", "gains", "metrics_by_cutoff", "split_summary"):
        getattr(result, name).to_csv(paths[name], index=False)
    return paths
