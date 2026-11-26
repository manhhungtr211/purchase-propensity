"""Assemble the training frame and split it temporally by cutoff.

* ``build_training_frame`` joins the feature panel with the label panel on
  ``(household_key, cutoff_day)``.
* ``split_by_cutoff`` assigns whole cutoffs to train/val/test so that label
  windows never overlap across splits.
* ``summarize_splits`` reports size and positive rate per split.
"""

from __future__ import annotations

import pandas as pd

from propensity.modeling.config import SplitConfig, split_config


class DatasetError(ValueError):
    """Raised when feature/label frames or split arguments are invalid."""


def build_training_frame(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    config: SplitConfig = split_config,
) -> pd.DataFrame:
    """Join features and labels one-to-one on ``(household_key, cutoff_day)``."""
    key = [config.household_col, config.cutoff_col]
    target = config.target_col

    missing_f = [c for c in key if c not in features.columns]
    if missing_f:
        raise DatasetError(f"Bảng feature thiếu cột khóa: {missing_f}")
    missing_l = [c for c in (*key, target) if c not in labels.columns]
    if missing_l:
        raise DatasetError(f"Bảng nhãn thiếu cột: {missing_l}")
    if target in features.columns:
        raise DatasetError(f"Bảng feature không được chứa cột nhãn {target!r}")
    if features.empty or labels.empty:
        raise DatasetError("Bảng feature hoặc bảng nhãn rỗng")
    if features.duplicated(key).any():
        raise DatasetError(f"Bảng feature bị trùng khóa {tuple(key)}")
    if labels.duplicated(key).any():
        raise DatasetError(f"Bảng nhãn bị trùng khóa {tuple(key)}")

    merged = features.merge(
        labels[[*key, target]],
        on=key,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    only_features = int((merged["_merge"] == "left_only").sum())
    only_labels = int((merged["_merge"] == "right_only").sum())
    if only_features or only_labels:
        raise DatasetError(
            "Tập khóa của feature và nhãn không khớp: "
            f"{only_features:,} dòng chỉ có feature, {only_labels:,} dòng chỉ có nhãn"
        )
    merged = merged.drop(columns="_merge")

    if merged[target].isna().any() or not merged[target].isin((0, 1)).all():
        raise DatasetError(f"Cột {target!r} chỉ được nhận giá trị 0 hoặc 1")
    merged[target] = merged[target].astype("int64")

    return merged.sort_values(key, ignore_index=True)


def split_by_cutoff(
    frame: pd.DataFrame,
    config: SplitConfig = split_config,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by cutoff into ``(train, val, test)``; each result carries the split column."""
    cutoff = config.cutoff_col
    if cutoff not in frame.columns:
        raise DatasetError(f"Bảng thiếu cột {cutoff!r}")

    day = frame[cutoff]
    masks = (
        day <= config.train_end_cutoff,
        (day > config.train_end_cutoff) & (day <= config.val_end_cutoff),
        day > config.val_end_cutoff,
    )
    parts: list[pd.DataFrame] = []
    for name, mask in zip(config.split_names, masks):
        part = frame.loc[mask].assign(**{config.split_col: name}).reset_index(drop=True)
        if part.empty:
            raise DatasetError(f"Split {name!r} không có dòng nào")
        parts.append(part)

    horizon = config.time.prediction_window_days
    for earlier, later in zip(parts[:-1], parts[1:]):
        last_cutoff = int(earlier[cutoff].max())
        first_cutoff = int(later[cutoff].min())
        if last_cutoff + horizon > first_cutoff:
            raise DatasetError(
                f"Cửa sổ nhãn của cutoff {last_cutoff} chồng sang cutoff {first_cutoff} "
                "của split kế tiếp"
            )
    return parts[0], parts[1], parts[2]


def summarize_splits(
    frame: pd.DataFrame,
    config: SplitConfig = split_config,
) -> pd.DataFrame:
    """One row per split: rows, households, cutoffs, cutoff range, positive rate."""
    needed = [
        config.split_col,
        config.household_col,
        config.cutoff_col,
        config.target_col,
    ]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise DatasetError(f"Bảng thiếu cột: {missing}")

    grouped = frame.groupby(config.split_col, sort=False)
    summary = grouped.agg(
        n_rows=(config.target_col, "size"),
        n_households=(config.household_col, "nunique"),
        n_cutoffs=(config.cutoff_col, "nunique"),
        min_cutoff=(config.cutoff_col, "min"),
        max_cutoff=(config.cutoff_col, "max"),
        positive_rate=(config.target_col, "mean"),
    )
    order = [n for n in config.split_names if n in summary.index]
    return summary.loc[order].reset_index()
