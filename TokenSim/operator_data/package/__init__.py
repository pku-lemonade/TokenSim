"""Operator datasets, provenance and table validation."""

from .data import OperatorDataPackage, TableIndex
from .metadata import (
    META_FILENAME,
    OperatorDataValidationError,
    PackageMeta,
    SourceRecord,
)
from .tables import (
    _read_table as _read_table,
    _write_table as _write_table,
    validate_rows,
)

__all__ = [
    "META_FILENAME",
    "OperatorDataPackage",
    "OperatorDataValidationError",
    "PackageMeta",
    "SourceRecord",
    "TableIndex",
    "validate_rows",
]
