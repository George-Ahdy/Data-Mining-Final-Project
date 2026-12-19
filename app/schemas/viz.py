"""Pydantic schemas for interactive Visualization builder and export."""

from typing import Any, Literal
from pydantic import BaseModel, Field


class FilterSpec(BaseModel):
    """Interactive numeric range and categorical value filters."""

    numeric_ranges: dict[str, list[float | None]] = Field(default_factory=dict)
    categorical_values: dict[str, list[str]] = Field(default_factory=dict)


class ChartBuildRequest(BaseModel):
    """Request to build a Plotly chart from the active working dataset."""

    chart_type: Literal[
        "histogram",
        "bar",
        "pie",
        "box",
        "scatter",
        "line",
        "heatmap",
        "count",
    ]
    x_column: str | None = None
    y_column: str | None = None
    color_column: str | None = None
    title: str | None = None
    filters: FilterSpec = Field(default_factory=FilterSpec)
    max_points: int = Field(default=5000, ge=100, le=20000)


class ChartBuildResponse(BaseModel):
    """Built Plotly figure JSON with filter counts and one-line insight."""

    chart_type: str
    rows_before_filter: int
    rows_after_filter: int
    figure: dict[str, Any]
    insight: str


class ChartExportHtmlRequest(BaseModel):
    """Request to export a Plotly figure dict as standalone HTML."""

    figure: dict[str, Any]
    title: str = "chart"
