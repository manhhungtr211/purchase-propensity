"""Reusable data-understanding tools for propensity projects."""

from propensity.data.overview import (
    OverviewReport,
    build_dunnhumby_overview,
    profile_dataset,
)
from propensity.data.purchases import PurchaseValidationError, valid_purchase_lines
from propensity.data.schema import ColumnRole, DatasetSpec, DatasetSpecError

__all__ = [
    "ColumnRole",
    "DatasetSpec",
    "DatasetSpecError",
    "OverviewReport",
    "PurchaseValidationError",
    "build_dunnhumby_overview",
    "profile_dataset",
    "valid_purchase_lines",
]
