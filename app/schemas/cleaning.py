"""Pydantic schemas for Data Cleaning operations and logs."""

from typing import Any, Literal
from pydantic import BaseModel, Field


class MissingValueRequest(BaseModel):
    """Request to handle missing values in a specific column."""

    column: str
    strategy: Literal["drop_rows", "drop_columns", "mean", "median", "mode", "constant", "ffill"]
    constant_value: str | float | int | bool | None = None


class DuplicateRemoveRequest(BaseModel):
    """Request to remove duplicate rows."""

    subset: list[str] | None = None
    keep: Literal["first", "last", "false"] = "first"


class DtypeConversionRequest(BaseModel):
    """Request to convert a column's data type."""

    column: str
    target_dtype: Literal["numeric", "category", "datetime", "string"]
    on_error: Literal["fail", "coerce"] = "fail"


class OutlierRequest(BaseModel):
    """Request to detect and optionally handle outliers in a numeric column."""

    column: str
    method: Literal["iqr", "zscore"] = "iqr"
    action: Literal["report", "remove", "cap"] = "report"
    threshold: float | None = Field(default=None, gt=0)


class CategoricalCleanRequest(BaseModel):
    """Request to normalize, map, or merge categories in a single column."""

    column: str
    trim_whitespace: bool = False
    lowercase: bool = False
    mapping: dict[str, str] | None = None
    merge_values: list[str] | None = None
    merge_into: str | None = None


class CleaningLogEntry(BaseModel):
    """Persisted audit log entry for a single cleaning operation."""

    operation: str
    columns: list[str]
    method: str
    parameters: dict[str, Any]
    timestamp: str
    rows_before: int
    rows_after: int
    missing_before: int
    missing_after: int
    outliers_detected: int | None = None
    affected_count: int
    details: dict[str, Any] = Field(default_factory=dict)
    message: str


class CleaningStateResponse(BaseModel):
    """Current cleaning overview, duplicate preview, column metadata, and log."""

    filename: str
    rows: int
    columns: int
    total_missing: int
    duplicate_count: int
    duplicate_preview: list[dict[str, Any]]
    column_names: list[str]
    numeric_columns: list[str]
    column_dtypes: dict[str, str]
    column_missing: dict[str, int]
    history: list[CleaningLogEntry]
