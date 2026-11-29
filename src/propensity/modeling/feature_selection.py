"""Correlation-based feature selection on the train split only.

``compute_correlation`` : |corr(feature, target)| and the |feature x feature| matrix, once per frame.
``select_by_correlation``: greedy filter. Numeric features are visited by |corr with target|,
                          strongest first; one is kept only if its |corr| with every feature already
                          kept is below ``threshold``. Categorical columns are always kept.
``save_selection`` / ``load_selection``: JSON (kept columns + the rule that produced them) and a CSV of
                          the dropped features with the feature that replaced them.
``config_with_features``: ``PipelineConfig`` restricted to the selected columns.

Only the train split is read, so neither validation nor test rows influence which features survive.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

from propensity.modeling.config import PipelineConfig, PreprocessConfig
from propensity.modeling.preprocess import select_model_columns

METHODS = ("spearman", "pearson")


class FeatureSelectionError(ValueError):
    """Raised when a selection request or a saved selection is invalid."""


@dataclass(frozen=True, slots=True)
class CorrelationTables:
    """Correlations computed once on the train rows and reused for every threshold."""

    method: str
    train_end_cutoff: int
    n_rows: int
    columns: tuple[str, ...]  # all model columns in frame order
    categorical: tuple[str, ...]
    target_corr: pd.Series  # |corr(feature, target)| of the numeric columns
    corr_matrix: pd.DataFrame  # |corr| between numeric columns


@dataclass(frozen=True, slots=True)
class CorrelationSelection:
    """Features kept at one threshold, with the rule and the dropped pairs that explain it."""

    method: str
    threshold: float
    train_end_cutoff: int
    n_rows: int
    n_total: int
    kept: tuple[str, ...]  # frame order
    categorical: tuple[str, ...]
    dropped: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def name(self) -> str:
        """Stable key, e.g. ``corr_spearman_t095``."""
        return f"corr_{self.method}_t{round(self.threshold * 100):03d}"

    @property
    def description(self) -> str:
        """One line for the feature-set registry."""
        return (
            f"correlation ({self.method}, threshold={self.threshold:g}) trên train cutoff<="
            f"{self.train_end_cutoff}: giữ {len(self.kept)}/{self.n_total} feature, "
            f"loại {self.n_total - len(self.kept)}"
        )


def compute_correlation(
    train: pd.DataFrame,
    preprocess: PreprocessConfig,
    train_end_cutoff: int,
    method: str = "spearman",
) -> CorrelationTables:
    """|corr| of every numeric model column with the target and with each other (train rows)."""
    if method not in METHODS:
        raise FeatureSelectionError(f"method phải thuộc {METHODS}")
    x, y = select_model_columns(train, preprocess)
    categorical = tuple(c for c in x.columns if isinstance(x[c].dtype, pd.CategoricalDtype))
    numeric = [c for c in x.columns if c not in categorical]
    if not numeric:
        raise FeatureSelectionError("Không có feature dạng số để tính tương quan")

    x_num = x[numeric].astype("float64")
    y_num = y.astype("float64")
    if method == "spearman":  # rank once; Pearson on ranks is Spearman and far faster
        x_num, y_num = x_num.rank(na_option="keep"), y_num.rank()
    target_corr = x_num.corrwith(y_num).abs().fillna(0.0).sort_values(ascending=False, kind="mergesort")
    corr_matrix = x_num.corr().abs().fillna(0.0)
    return CorrelationTables(
        method=method,
        train_end_cutoff=int(train_end_cutoff),
        n_rows=len(x),
        columns=tuple(x.columns),
        categorical=categorical,
        target_corr=target_corr,
        corr_matrix=corr_matrix,
    )


def select_by_correlation(tables: CorrelationTables, threshold: float) -> CorrelationSelection:
    """Greedy filter at ``threshold``: drop a feature whose |corr| with a kept one is >= threshold."""
    if not 0.0 < threshold <= 1.0:
        raise FeatureSelectionError("threshold phải nằm trong (0, 1]")
    order = list(tables.target_corr.index)
    matrix = tables.corr_matrix
    kept_numeric: list[str] = []
    dropped_rows: list[dict[str, object]] = []
    for col in order:
        if not kept_numeric:
            kept_numeric.append(col)
            continue
        against_kept = matrix.loc[col, kept_numeric]
        partner = str(against_kept.idxmax())
        value = float(against_kept.loc[partner])
        if value >= threshold:
            dropped_rows.append(
                {
                    "dropped_feature": col,
                    "kept_partner": partner,
                    "pair_abs_corr": value,
                    "dropped_target_corr": float(tables.target_corr.loc[col]),
                    "partner_target_corr": float(tables.target_corr.loc[partner]),
                }
            )
        else:
            kept_numeric.append(col)

    keep = set(kept_numeric) | set(tables.categorical)
    kept = tuple(c for c in tables.columns if c in keep)  # frame order -> stable feature hash
    dropped = pd.DataFrame(
        dropped_rows,
        columns=["dropped_feature", "kept_partner", "pair_abs_corr", "dropped_target_corr", "partner_target_corr"],
    )
    return CorrelationSelection(
        method=tables.method,
        threshold=float(threshold),
        train_end_cutoff=tables.train_end_cutoff,
        n_rows=tables.n_rows,
        n_total=len(tables.columns),
        kept=kept,
        categorical=tables.categorical,
        dropped=dropped.sort_values("pair_abs_corr", ascending=False, kind="mergesort", ignore_index=True),
    )


# ---------------------------------------------------------------------- saving
def save_selection(selection: CorrelationSelection, root: str | Path) -> Path:
    """Write ``<root>/<name>.json`` and ``<root>/<name>_dropped.csv``; returns the JSON path."""
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{selection.name}.json"
    path.write_text(
        json.dumps(
            {
                "name": selection.name,
                "description": selection.description,
                "rule": "correlation",
                "method": selection.method,
                "threshold": selection.threshold,
                "train_end_cutoff": selection.train_end_cutoff,
                "n_train_rows": selection.n_rows,
                "n_total": selection.n_total,
                "n_kept": len(selection.kept),
                "categorical": list(selection.categorical),
                "kept": list(selection.kept),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    selection.dropped.to_csv(base / f"{selection.name}_dropped.csv", index=False)
    return path


def load_selection(path: str | Path) -> CorrelationSelection:
    """Read a selection written by ``save_selection``."""
    file = Path(path)
    if not file.is_file():
        raise FeatureSelectionError(f"Không tìm thấy {file}")
    data = json.loads(file.read_text(encoding="utf-8"))
    dropped_path = file.with_name(f"{file.stem}_dropped.csv")
    dropped = pd.read_csv(dropped_path) if dropped_path.is_file() else pd.DataFrame()
    return CorrelationSelection(
        method=data["method"],
        threshold=float(data["threshold"]),
        train_end_cutoff=int(data["train_end_cutoff"]),
        n_rows=int(data["n_train_rows"]),
        n_total=int(data["n_total"]),
        kept=tuple(data["kept"]),
        categorical=tuple(data["categorical"]),
        dropped=dropped,
    )


def config_with_features(config: PipelineConfig, columns: tuple[str, ...] | list[str]) -> PipelineConfig:
    """``config`` that trains on exactly ``columns`` (in that order)."""
    preprocess = replace(config.preprocess, feature_columns=tuple(columns))
    return replace(config, preprocess=preprocess)


def group_summary(selection: CorrelationSelection, groups: dict[str, list[str]]) -> pd.DataFrame:
    """Per feature group: how many columns existed, were kept and were dropped."""
    kept = set(selection.kept)
    rows = []
    for name, columns in groups.items():
        n_keep = sum(c in kept for c in columns)
        rows.append({"nhom_feature": name, "ban_dau": len(columns), "giu_lai": n_keep, "loai": len(columns) - n_keep})
    return pd.DataFrame(rows)

