"""Pydantic schemas for Exploratory Data Analysis (EDA)."""

from typing import Any, Literal
from pydantic import BaseModel, Field


class DescriptiveStatsResponse(BaseModel):
    """Descriptive statistics for numeric and categorical columns."""

    numeric_stats: dict[str, dict[str, Any]]
    categorical_stats: dict[str, dict[str, Any]]


class FrequencyRequest(BaseModel):
    """Request for frequency distribution of a single column."""

    column: str
    top_n: int = Field(default=20, ge=1, le=100)


class FrequencyResponse(BaseModel):
    """Frequency distribution table for a column."""

    column: str
    dtype: str
    total_count: int
    missing_count: int
    items: list[dict[str, Any]]


class GroupByRequest(BaseModel):
    """Request for group-by aggregation."""

    group_by: list[str] = Field(..., min_length=1, max_length=3)
    target_column: str | None = None
    agg_func: Literal["count", "sum", "mean", "median", "min", "max", "std"] = "count"


class GroupByResponse(BaseModel):
    """Group-by aggregation result."""

    group_by: list[str]
    target_column: str | None
    agg_func: str
    columns: list[str]
    rows: list[dict[str, Any]]


class CorrelationRequest(BaseModel):
    """Request for correlation matrix."""

    method: Literal["pearson", "spearman"] = "pearson"


class CorrelationResponse(BaseModel):
    """Correlation matrix and strongest pair insight."""

    method: str
    columns: list[str]
    matrix: list[list[float | None]]
    strongest_pair: dict[str, Any] | None = None
    note: str | None = None


class UnivariateRequest(BaseModel):
    """Request for univariate analysis of a column."""

    column: str


class UnivariateResponse(BaseModel):
    """Univariate summary, Plotly chart JSON, and insight."""

    column: str
    kind: str
    stats: dict[str, Any]
    figure: dict[str, Any]
    insight: str


class BivariateRequest(BaseModel):
    """Request for bivariate analysis of two columns."""

    x_column: str
    y_column: str


class BivariateResponse(BaseModel):
    """Bivariate summary, Plotly chart JSON, and insight."""

    x_column: str
    y_column: str
    relationship_type: str
    summary: dict[str, Any]
    figure: dict[str, Any]
    insight: str


class MultivariateRequest(BaseModel):
    """Request for multivariate analysis across 2-6 columns."""

    columns: list[str] = Field(..., min_length=2, max_length=6)
    color_column: str | None = None


class MultivariateResponse(BaseModel):
    """Multivariate Plotly chart JSON and insight."""

    columns: list[str]
    figure: dict[str, Any]
    insight: str
