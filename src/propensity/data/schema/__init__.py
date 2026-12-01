"""Semantic dataset contracts and role inference."""

from propensity.data.schema.infer import infer_role, resolve_schema
from propensity.data.schema.spec import ColumnRole, DatasetSpec, DatasetSpecError

__all__ = [
    "ColumnRole",
    "DatasetSpec",
    "DatasetSpecError",
    "infer_role",
    "resolve_schema",
]
