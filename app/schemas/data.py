"""Pydantic schemas for Data Lab upload, explorer, and dashboard responses."""

from typing import Any
from pydantic import BaseModel


class ColumnInfo(BaseModel):
    """Metadata for a single DataFrame column."""

    name: str
    dtype: str
    kind: str  # "numeric" or "categorical"
    missing_count: int
    missing_pct: float
    unique_count: int


class DatasetSummaryResponse(BaseModel):
    """Full Data Explorer summary for the active session dataset."""

    filename: str
    sheet_name: str | None = None
    rows: int
    columns: int
    numeric_columns: list[str]
    categorical_columns: list[str]
    column_details: list[ColumnInfo]
    total_missing: int
    missing_pct: float
    duplicate_rows: int
    memory_usage_kb: float
    describe_numeric: dict[str, dict[str, Any]]
    describe_categorical: dict[str, dict[str, Any]]
    head_rows: list[dict[str, Any]]
    tail_rows: list[dict[str, Any]]


class DashboardKPIs(BaseModel):
    """Key performance indicators for the Data Lab Dashboard."""

    rows: int
    columns: int
    missing_pct: float
    duplicate_rows: int
    numeric_count: int
    categorical_count: int


class DashboardResponse(BaseModel):
    """Dashboard KPIs and Plotly chart JSON payloads."""

    filename: str
    sheet_name: str | None = None
    kpis: DashboardKPIs
    missing_chart: dict[str, Any]
    dtype_chart: dict[str, Any]
