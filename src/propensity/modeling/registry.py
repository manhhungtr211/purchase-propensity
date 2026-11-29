"""File-based registry of training runs: one versioned folder per run plus ``index.csv``.

``save_run``     : write a finished ``TrainingResult`` into ``<root>/v001``, ``v002``, ... with a
                   ``manifest.json`` (config, features, post-training parameters, metrics, code
                   and data fingerprints, note) and append one row to ``<root>/index.csv``.
``feature sets`` : each distinct (feature columns, feature definition) pair gets a name
                   ``FS_001``, ``FS_002``, ... in ``feature_sets.csv``; runs with the same pair
                   reuse the name, and a new set records its closest earlier set as ``parent``.
``load_index``   : the index as a table (one row per run).
``load_manifest``: the manifest of one run.
``compare_runs`` : parameters that differ between runs, followed by their metrics.
``feature_diff`` : feature columns added / removed between two runs.

No external tracking service is needed; everything is plain JSON / CSV / LightGBM text.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, is_dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from propensity.modeling.boosters import feature_importance
from propensity.modeling.pipeline import TrainingResult, save_artifacts

INDEX_NAME = "index.csv"
FEATURE_SETS_NAME = "feature_sets.csv"
MANIFEST_NAME = "manifest.json"
_VERSION_RE = re.compile(r"^v(\d+)$")
_VERSION_WIDTH = 3
_CONFIG_KEYS = {"lightgbm": "model", "xgboost": "xgboost", "catboost": "catboost"}
_INDEX_METRICS = ("roc_auc", "pr_auc", "log_loss", "lift_top")
_LIBRARIES = ("lightgbm", "scikit-learn", "pandas", "numpy")


class RegistryError(ValueError):
    """Raised when a run cannot be saved, found or compared."""


# --------------------------------------------------------------------- helpers
def _jsonable(value: Any) -> Any:
    """Convert dataclasses, numpy scalars, tuples and paths into plain JSON values."""
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def short_hash(value: Any) -> str:
    """First 8 hex chars of the SHA-256 of ``value``'s canonical JSON form."""
    text = json.dumps(_jsonable(value), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts into ``a.b.c`` keys; lists stay as values."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def _git_info(cwd: Path) -> dict[str, Any]:
    """Commit hash and dirty flag of the repository containing ``cwd`` (None if unavailable)."""

    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=15, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def _library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


# -------------------------------------------------------------------- versions
def list_versions(root: str | Path) -> list[str]:
    """Existing run versions under ``root`` in ascending order."""
    base = Path(root)
    if not base.is_dir():
        return []
    found = [
        (int(m.group(1)), p.name)
        for p in base.iterdir()
        if p.is_dir() and (m := _VERSION_RE.match(p.name))
    ]
    return [name for _, name in sorted(found)]


def next_version(root: str | Path) -> str:
    """Next free version name: ``v001`` for an empty registry, else highest + 1."""
    existing = list_versions(root)
    number = int(existing[-1][1:]) + 1 if existing else 1
    return f"v{number:0{_VERSION_WIDTH}d}"


# ----------------------------------------------------------------- feature sets
def load_feature_sets(root: str | Path) -> pd.DataFrame:
    """Named feature sets (empty frame if none yet)."""
    path = Path(root) / FEATURE_SETS_NAME
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def _resolve_feature_set(
    root: Path, columns: list[str], columns_hash: str, definition_hash: str, version: str
) -> tuple[str, dict[str, Any] | None]:
    """Name for this feature set, plus the row to register if it is new (else ``None``)."""
    table = load_feature_sets(root)
    if not table.empty:
        same = table[
            (table["columns_hash"] == columns_hash) & (table["definition_hash"] == definition_hash)
        ]
        if not same.empty:
            return str(same.iloc[0]["feature_set"]), None

    name = f"FS_{len(table) + 1:03d}"
    parent = ""
    best = -1.0
    mine = set(columns)
    for _, row in table.iterrows():
        other = set(load_manifest(root, str(row["first_version"]))["features"]["columns"])
        overlap = len(mine & other) / len(mine | other)
        if overlap >= best:  # ties go to the most recent set
            best, parent = overlap, str(row["feature_set"])
    return name, {
        "feature_set": name,
        "columns_hash": columns_hash,
        "definition_hash": definition_hash,
        "n_features": len(columns),
        "parent": parent,
        "first_version": version,
    }


# ------------------------------------------------------------------- save a run
def _build_manifest(
    result: TrainingResult,
    version: str,
    note: str,
    root: Path,
    feature_set: str,
    role: str = "",
    feature_set_note: str = "",
) -> dict[str, Any]:
    if result.config is None:
        raise RegistryError("TrainingResult thiếu config; hãy tạo kết quả bằng run_training_pipeline")
    config = result.config
    model = result.model
    importance_type, importance = feature_importance(model)
    metrics = {
        str(row["split"]): {k: v for k, v in row.items() if k != "split"}
        for row in result.metrics.to_dict(orient="records")
    }
    return _jsonable(
        {
            "version": version,
            "model_name": model.model_type,
            "role": role,
            "note": note,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "code": {"git": _git_info(root if root.is_dir() else root.parent), "libraries": _library_versions()},
            "data": result.data_info,
            "timings": result.timings,
            "features": {
                "feature_set": feature_set,
                "description": feature_set_note,
                "n_features": len(model.feature_columns),
                "columns_hash": short_hash(list(model.feature_columns)),
                "columns": list(model.feature_columns),
                "definition_hash": short_hash(result.feature_config),
                "definition": result.feature_config,
            },
            "train_config": {"hash": short_hash(config), "config": config},
            "post_train": {
                "model_type": model.model_type,
                "best_iteration": model.best_iteration,
                "preprocess_params": result.params,
                "importance_type": importance_type,
                "feature_importance": importance,
                "split_rows": result.split_summary.to_dict(orient="records"),
            },
            "metrics": metrics,
        }
    )


def _index_row(manifest: dict[str, Any]) -> dict[str, Any]:
    model_type = manifest["post_train"].get("model_type", "lightgbm")
    model_cfg = manifest["train_config"]["config"][_CONFIG_KEYS[model_type]]
    git = manifest["code"]["git"]
    row: dict[str, Any] = {
        "version": manifest["version"],
        "role": manifest.get("role", ""),
        "created_at": manifest["created_at"],
        "note": manifest["note"],
        "git_commit": (git.get("commit") or "")[:8],
        "git_dirty": git.get("dirty"),
        "model": model_type,
        "feature_set": manifest["features"]["feature_set"],
        "n_features": manifest["features"]["n_features"],
        "features_hash": manifest["features"]["columns_hash"],
        "feature_def_hash": manifest["features"]["definition_hash"],
        "config_hash": manifest["train_config"]["hash"],
        "best_iteration": manifest["post_train"]["best_iteration"],
        "pipeline_seconds": manifest.get("timings", {}).get("pipeline_seconds"),
    }
    row["learning_rate"] = model_cfg.get("learning_rate")
    row["params"] = "; ".join(
        f"{k}={v}" for k, v in model_cfg.items() if k not in ("n_jobs", "thread_count")
    )
    for split, values in manifest["metrics"].items():
        for name in _INDEX_METRICS:
            row[f"{split}_{name}"] = values.get(name)
    return row


def save_run(
    result: TrainingResult,
    root: str | Path,
    note: str,
    role: str = "",
    feature_set_note: str = "",
) -> tuple[str, Path]:
    """Save ``result`` as the next version under ``root``; returns ``(version, run_dir)``.

    ``note`` is a required one-line description of what changed in this run. ``role`` labels the
    run (``baseline_default`` for default parameters, ``best_tpe`` for the tuned model).
    ``feature_set_note`` describes how the feature columns were chosen (for example the correlation
    threshold); it is stored in ``feature_sets.csv`` when the feature set is first registered.
    """
    note = (note or "").strip()
    if not note:
        raise RegistryError("Cần ghi chú (note) mô tả run này")
    if "\n" in note:
        raise RegistryError("note chỉ gồm một dòng")

    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    version = next_version(base)
    run_dir = base / version
    run_dir.mkdir()  # fails if the version already exists (never overwrites a run)

    columns = list(result.model.feature_columns)
    feature_set, new_set = _resolve_feature_set(
        base, columns, short_hash(columns), short_hash(result.feature_config), version
    )
    manifest = _build_manifest(
        result, version, note, base, feature_set, role.strip(), feature_set_note.strip()
    )
    save_artifacts(result, run_dir)
    (run_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if new_set is not None:
        new_set["description"] = feature_set_note.strip()
        sets = load_feature_sets(base)
        new_row_fs = pd.DataFrame([new_set])
        sets = new_row_fs if sets.empty else pd.concat([sets, new_row_fs], ignore_index=True)
        sets.to_csv(base / FEATURE_SETS_NAME, index=False)

    new_row = pd.DataFrame([_index_row(manifest)])
    index_path = base / INDEX_NAME
    index = pd.concat([pd.read_csv(index_path), new_row], ignore_index=True) if index_path.is_file() else new_row
    index.to_csv(index_path, index=False)
    return version, run_dir


# ------------------------------------------------------------------------ read
def load_index(root: str | Path) -> pd.DataFrame:
    """The run index, one row per run (empty frame if nothing was saved yet)."""
    path = Path(root) / INDEX_NAME
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def load_manifest(root: str | Path, version: str) -> dict[str, Any]:
    """Manifest of one run."""
    path = Path(root) / version / MANIFEST_NAME
    if not path.is_file():
        raise RegistryError(f"Không tìm thấy run {version!r} trong {Path(root)}")
    return json.loads(path.read_text(encoding="utf-8"))


def find_runs(
    root: str | Path,
    model_name: str | None = None,
    role: str | None = None,
    features_hash: str | None = None,
) -> pd.DataFrame:
    """Index rows matching every given filter (``model``, ``role``, ``features_hash``)."""
    index = load_index(root)
    if index.empty:
        return index
    if "role" not in index.columns:
        index["role"] = ""
    index["role"] = index["role"].fillna("")
    mask = pd.Series(True, index=index.index)
    if model_name is not None:
        mask &= index["model"] == model_name
    if role is not None:
        mask &= index["role"] == role
    if features_hash is not None:
        mask &= index["features_hash"] == features_hash
    return index[mask].reset_index(drop=True)


def latest_version(root: str | Path) -> str | None:
    """Highest saved version, or ``None`` if there are no runs."""
    versions = list_versions(root)
    return versions[-1] if versions else None


# --------------------------------------------------------------------- compare
def compare_runs(root: str | Path, versions: list[str]) -> pd.DataFrame:
    """Rows = parameters that differ between ``versions``, then every metric; columns = versions.

    Compared: the training config, feature-definition config, number of features, feature-set
    hash and best iteration. Metrics are always shown as ``<split>.<metric>``.
    """
    if len(versions) < 2:
        raise RegistryError("Cần ít nhất hai version để so sánh")
    manifests = {v: load_manifest(root, v) for v in versions}

    params: dict[str, dict[str, Any]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    for version, m in manifests.items():
        flat = _flatten({"config": m["train_config"]["config"]})
        flat.update(_flatten({"feature_def": m["features"]["definition"]}))
        flat["model_type"] = m["post_train"].get("model_type", "lightgbm")
        flat["feature_set"] = m["features"].get("feature_set")
        flat["n_features"] = m["features"]["n_features"]
        flat["features_hash"] = m["features"]["columns_hash"]
        flat["best_iteration"] = m["post_train"]["best_iteration"]
        flat.update(_flatten({"timing": m.get("timings", {})}))
        params[version] = flat
        metrics[version] = _flatten({"metric": m["metrics"]})

    table = pd.DataFrame(params).reindex(columns=versions)
    differs = table.apply(lambda row: len({json.dumps(v, sort_keys=True, default=str) for v in row}) > 1, axis=1)
    table = table[differs]
    metric_table = pd.DataFrame(metrics).reindex(columns=versions)
    metric_table.index = [i.removeprefix("metric.") for i in metric_table.index]
    return pd.concat([table, metric_table])


def feature_diff(root: str | Path, version_a: str, version_b: str) -> dict[str, list[str]]:
    """Feature columns present only in ``version_b`` (``added``) or only in ``version_a`` (``removed``)."""
    cols_a = load_manifest(root, version_a)["features"]["columns"]
    cols_b = load_manifest(root, version_b)["features"]["columns"]
    return {
        "added": [c for c in cols_b if c not in set(cols_a)],
        "removed": [c for c in cols_a if c not in set(cols_b)],
    }
