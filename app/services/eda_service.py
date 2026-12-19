"""Dataset-independent Exploratory Data Analysis (EDA) service."""

import json
import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from app.schemas.eda import (
    BivariateRequest,
    BivariateResponse,
    CorrelationResponse,
    DescriptiveStatsResponse,
    FrequencyResponse,
    GroupByRequest,
    GroupByResponse,
    MultivariateRequest,
    MultivariateResponse,
    UnivariateResponse,
)
from app.services.data_service import _records_to_json_safe, _to_json_safe, split_column_types


class EdaValidationError(Exception):
    """Raised when an EDA request references invalid columns or incompatible types."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _validate_col(df: pd.DataFrame, col: str) -> None:
    if col not in df.columns:
        raise EdaValidationError(f"Column '{col}' does not exist in the dataset.")


def _is_numeric(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))


def compute_descriptive_stats(df: pd.DataFrame) -> DescriptiveStatsResponse:
    """Compute mean, median, mode, std, min, max for numeric and summary for categorical columns."""
    if df.empty:
        raise EdaValidationError("Dataset has 0 rows; descriptive statistics cannot be computed.")

    numeric_cols, categorical_cols = split_column_types(df)
    numeric_stats: dict[str, dict[str, Any]] = {}
    for col in numeric_cols:
        s = df[col].dropna()
        mode_series = s.mode()
        numeric_stats[col] = {
            "count": int(len(s)),
            "missing": int(df[col].isna().sum()),
            "mean": _to_json_safe(s.mean()) if not s.empty else None,
            "median": _to_json_safe(s.median()) if not s.empty else None,
            "mode": _to_json_safe(mode_series.iloc[0]) if not mode_series.empty else None,
            "std": _to_json_safe(s.std(ddof=1)) if len(s) > 1 else (0.0 if len(s) == 1 else None),
            "min": _to_json_safe(s.min()) if not s.empty else None,
            "max": _to_json_safe(s.max()) if not s.empty else None,
        }

    categorical_stats: dict[str, dict[str, Any]] = {}
    for col in categorical_cols:
        s = df[col].dropna()
        vc = s.astype(str).value_counts()
        categorical_stats[col] = {
            "count": int(len(s)),
            "missing": int(df[col].isna().sum()),
            "unique": int(s.nunique()),
            "mode": str(vc.index[0]) if not vc.empty else None,
            "mode_freq": int(vc.iloc[0]) if not vc.empty else 0,
        }

    return DescriptiveStatsResponse(
        numeric_stats=numeric_stats,
        categorical_stats=categorical_stats,
    )


def compute_frequency_distribution(
    df: pd.DataFrame,
    column: str,
    top_n: int = 20,
) -> FrequencyResponse:
    """Compute frequency distribution (counts and percentages) for a column."""
    _validate_col(df, column)
    total = int(len(df))
    missing = int(df[column].isna().sum())
    vc = df[column].dropna().astype(str).value_counts().head(top_n)
    non_null_total = total - missing

    items = [
        {
            "value": str(val),
            "count": int(cnt),
            "pct": round((int(cnt) / non_null_total) * 100, 2) if non_null_total > 0 else 0.0,
        }
        for val, cnt in vc.items()
    ]
    return FrequencyResponse(
        column=column,
        dtype=str(df[column].dtype),
        total_count=total,
        missing_count=missing,
        items=items,
    )


def compute_groupby(df: pd.DataFrame, req: GroupByRequest) -> GroupByResponse:
    """Perform group-by aggregation on the working DataFrame."""
    for col in req.group_by:
        _validate_col(df, col)

    if req.agg_func != "count":
        if not req.target_column:
            raise EdaValidationError(
                f"target_column is required for aggregation function '{req.agg_func}'."
            )
        _validate_col(df, req.target_column)
        if not _is_numeric(df[req.target_column]):
            raise EdaValidationError(
                f"Aggregation '{req.agg_func}' requires a numeric target column; '{req.target_column}' has dtype '{df[req.target_column].dtype}'."
            )

    grouped = df.groupby(req.group_by, dropna=False)
    if req.agg_func == "count":
        if req.target_column:
            _validate_col(df, req.target_column)
            result_df = grouped[req.target_column].count().reset_index(name="count")
        else:
            result_df = grouped.size().reset_index(name="count")
    else:
        agg_series = getattr(grouped[req.target_column], req.agg_func)()
        result_df = agg_series.reset_index(name=f"{req.target_column}_{req.agg_func}")

    result_df = result_df.head(500)
    return GroupByResponse(
        group_by=req.group_by,
        target_column=req.target_column,
        agg_func=req.agg_func,
        columns=[str(c) for c in result_df.columns],
        rows=_records_to_json_safe(result_df),
    )


def compute_correlation(df: pd.DataFrame, method: str = "pearson") -> CorrelationResponse:
    """Compute Pearson or Spearman correlation matrix across numeric columns."""
    numeric_cols, _ = split_column_types(df)
    if len(numeric_cols) < 2:
        return CorrelationResponse(
            method=method,
            columns=numeric_cols,
            matrix=[],
            strongest_pair=None,
            note="At least 2 numeric columns are required to compute a correlation matrix.",
        )

    corr_df = df[numeric_cols].corr(method=method)
    matrix: list[list[float | None]] = []
    strongest_pair: dict[str, Any] | None = None
    best_abs = -1.0

    for i, row_col in enumerate(numeric_cols):
        row_vals: list[float | None] = []
        for j, col_col in enumerate(numeric_cols):
            val = corr_df.iloc[i, j]
            if pd.isna(val) or math.isnan(float(val)):
                row_vals.append(None)
            else:
                r = round(float(val), 4)
                row_vals.append(r)
                if i < j and abs(r) > best_abs:
                    best_abs = abs(r)
                    strongest_pair = {"col_a": row_col, "col_b": col_col, "value": r}
        matrix.append(row_vals)

    return CorrelationResponse(
        method=method,
        columns=numeric_cols,
        matrix=matrix,
        strongest_pair=strongest_pair,
        note=None,
    )


def compute_univariate(df: pd.DataFrame, column: str) -> UnivariateResponse:
    """Run univariate analysis with summary stats, Plotly figure, and one-line insight."""
    _validate_col(df, column)
    s = df[column].dropna()
    if s.empty:
        raise EdaValidationError(f"Column '{column}' contains only missing values.")

    if _is_numeric(df[column]):
        mean_v = float(s.mean())
        median_v = float(s.median())
        std_v = float(s.std(ddof=1)) if len(s) > 1 else 0.0
        stats = {
            "count": int(len(s)),
            "mean": round(mean_v, 4),
            "median": round(median_v, 4),
            "std": round(std_v, 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }
        fig = go.Figure(data=[go.Histogram(x=s.tolist(), marker_color="#0d6efd", name=column)])
        fig.update_layout(
            title=f"Univariate Distribution: {column}",
            xaxis_title=column,
            yaxis_title="Count",
            template="plotly_white",
        )
        insight = f"'{column}' ranges from {stats['min']} to {stats['max']} with mean {stats['mean']} and median {stats['median']}."
        kind = "numeric"
    else:
        vc = s.astype(str).value_counts().head(20)
        stats = {
            "count": int(len(s)),
            "unique": int(s.nunique()),
            "top": str(vc.index[0]),
            "top_freq": int(vc.iloc[0]),
        }
        fig = go.Figure(
            data=[go.Bar(x=[str(k) for k in vc.index], y=[int(v) for v in vc.values], marker_color="#198754")]
        )
        fig.update_layout(
            title=f"Univariate Frequency (Top 20): {column}",
            xaxis_title=column,
            yaxis_title="Count",
            template="plotly_white",
        )
        insight = f"'{column}' has {stats['unique']} unique value(s); most frequent is '{stats['top']}' ({stats['top_freq']} rows)."
        kind = "categorical"

    return UnivariateResponse(
        column=column,
        kind=kind,
        stats=stats,
        figure=json.loads(fig.to_json()),
        insight=insight,
    )


def compute_bivariate(df: pd.DataFrame, req: BivariateRequest) -> BivariateResponse:
    """Run bivariate analysis between two columns."""
    _validate_col(df, req.x_column)
    _validate_col(df, req.y_column)
    x_num = _is_numeric(df[req.x_column])
    y_num = _is_numeric(df[req.y_column])

    pair_df = df[[req.x_column, req.y_column]].dropna()
    if pair_df.empty:
        raise EdaValidationError("Selected columns have no overlapping non-null rows.")

    if x_num and y_num:
        sample_df = pair_df.sample(n=min(len(pair_df), 5000), random_state=42) if len(pair_df) > 5000 else pair_df
        corr_val = pair_df[req.x_column].corr(pair_df[req.y_column])
        r = None if pd.isna(corr_val) else round(float(corr_val), 4)
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=sample_df[req.x_column].tolist(),
                    y=sample_df[req.y_column].tolist(),
                    mode="markers",
                    marker={"color": "#0d6efd", "opacity": 0.7},
                )
            ]
        )
        fig.update_layout(
            title=f"{req.y_column} vs {req.x_column}",
            xaxis_title=req.x_column,
            yaxis_title=req.y_column,
            template="plotly_white",
        )
        insight = (
            f"Pearson correlation between '{req.x_column}' and '{req.y_column}' is {r}."
            if r is not None
            else f"Correlation between '{req.x_column}' and '{req.y_column}' is undefined (constant values)."
        )
        return BivariateResponse(
            x_column=req.x_column,
            y_column=req.y_column,
            relationship_type="numeric_vs_numeric",
            summary={"pearson_r": r, "n": int(len(pair_df))},
            figure=json.loads(fig.to_json()),
            insight=insight,
        )

    if not x_num and y_num or (x_num and not y_num):
        cat_col = req.x_column if not x_num else req.y_column
        num_col = req.y_column if y_num else req.x_column
        top_cats = pair_df[cat_col].astype(str).value_counts().head(15).index.tolist()
        sub = pair_df[pair_df[cat_col].astype(str).isin(top_cats)]
        fig = go.Figure()
        for cat in top_cats:
            vals = sub.loc[sub[cat_col].astype(str) == cat, num_col].tolist()
            fig.add_trace(go.Box(y=vals, name=str(cat)))
        fig.update_layout(
            title=f"{num_col} by {cat_col}",
            xaxis_title=cat_col,
            yaxis_title=num_col,
            template="plotly_white",
        )
        means = sub.groupby(sub[cat_col].astype(str))[num_col].mean()
        top_group = str(means.idxmax())
        insight = f"Across top categories of '{cat_col}', '{top_group}' has the highest mean '{num_col}' ({round(float(means.max()), 3)})."
        return BivariateResponse(
            x_column=req.x_column,
            y_column=req.y_column,
            relationship_type="categorical_vs_numeric",
            summary={"categories_shown": len(top_cats), "n": int(len(pair_df))},
            figure=json.loads(fig.to_json()),
            insight=insight,
        )

    # Categorical vs Categorical
    top_x = pair_df[req.x_column].astype(str).value_counts().head(12).index.tolist()
    sub = pair_df[pair_df[req.x_column].astype(str).isin(top_x)]
    ct = pd.crosstab(sub[req.x_column].astype(str), sub[req.y_column].astype(str))
    top_y = ct.sum(axis=0).sort_values(ascending=False).head(8).index.tolist()
    ct = ct[top_y]

    fig = go.Figure()
    for y_val in ct.columns:
        fig.add_trace(go.Bar(x=[str(idx) for idx in ct.index], y=[int(v) for v in ct[y_val]], name=str(y_val)))
    fig.update_layout(
        title=f"{req.x_column} vs {req.y_column} Counts",
        xaxis_title=req.x_column,
        yaxis_title="Count",
        barmode="group",
        template="plotly_white",
    )
    insight = f"Cross-tabulation of '{req.x_column}' and '{req.y_column}' across {len(pair_df)} non-null rows."
    return BivariateResponse(
        x_column=req.x_column,
        y_column=req.y_column,
        relationship_type="categorical_vs_categorical",
        summary={"n": int(len(pair_df))},
        figure=json.loads(fig.to_json()),
        insight=insight,
    )


def compute_multivariate(df: pd.DataFrame, req: MultivariateRequest) -> MultivariateResponse:
    """Run multivariate analysis across 2-6 selected columns."""
    for col in req.columns:
        _validate_col(df, col)
    if req.color_column:
        _validate_col(df, req.color_column)

    numeric_selected = [c for c in req.columns if _is_numeric(df[c])]
    if len(numeric_selected) >= 2:
        cols_to_use = numeric_selected[:4]
        sub = df[cols_to_use + ([req.color_column] if req.color_column else [])].dropna()
        if sub.empty:
            raise EdaValidationError("No complete non-null rows for selected columns.")
        if len(sub) > 1500:
            sub = sub.sample(n=1500, random_state=42)

        dimensions = [{"label": c, "values": sub[c].tolist()} for c in cols_to_use]
        marker_cfg: dict[str, Any] = {"size": 5, "opacity": 0.7}
        if req.color_column:
            if _is_numeric(sub[req.color_column]):
                marker_cfg["color"] = sub[req.color_column].tolist()
                marker_cfg["colorscale"] = "Viridis"
                marker_cfg["showscale"] = True
            else:
                codes = pd.Categorical(sub[req.color_column].astype(str)).codes.tolist()
                marker_cfg["color"] = codes
                marker_cfg["colorscale"] = "Portland"

        fig = go.Figure(data=[go.Splom(dimensions=dimensions, marker=marker_cfg)])
        fig.update_layout(
            title=f"Multivariate Scatter Matrix ({', '.join(cols_to_use)})",
            height=600,
            template="plotly_white",
        )
        insight = f"Scatter matrix across {len(cols_to_use)} numeric columns ({len(sub)} rows shown)."
        return MultivariateResponse(columns=cols_to_use, figure=json.loads(fig.to_json()), insight=insight)

    # Fallback when fewer than 2 numeric columns are selected: grouped mean or frequency comparison
    if len(numeric_selected) == 1:
        num_col = numeric_selected[0]
        cat_col = next(c for c in req.columns if c != num_col)
        top_cats = df[cat_col].astype(str).value_counts().head(15).index.tolist()
        sub = df[df[cat_col].astype(str).isin(top_cats)]
        grouped = sub.groupby(sub[cat_col].astype(str))[num_col].mean().sort_values(ascending=False)
        fig = go.Figure(
            data=[go.Bar(x=[str(k) for k in grouped.index], y=[round(float(v), 4) for v in grouped.values])]
        )
        fig.update_layout(
            title=f"Mean {num_col} by {cat_col}",
            xaxis_title=cat_col,
            yaxis_title=f"Mean {num_col}",
            template="plotly_white",
        )
        insight = f"Grouped mean of '{num_col}' across top categories of '{cat_col}'."
        return MultivariateResponse(columns=req.columns, figure=json.loads(fig.to_json()), insight=insight)

    # All categorical columns
    c1, c2 = req.columns[0], req.columns[1]
    top_1 = df[c1].astype(str).value_counts().head(12).index.tolist()
    sub = df[df[c1].astype(str).isin(top_1)]
    ct = pd.crosstab(sub[c1].astype(str), sub[c2].astype(str))
    top_2 = ct.sum(axis=0).sort_values(ascending=False).head(8).index.tolist()
    ct = ct[top_2]
    fig = go.Figure()
    for val in ct.columns:
        fig.add_trace(go.Bar(x=[str(i) for i in ct.index], y=[int(v) for v in ct[val]], name=str(val)))
    fig.update_layout(
        title=f"Multivariate Categorical Breakdown: {c1} vs {c2}",
        xaxis_title=c1,
        yaxis_title="Count",
        barmode="stack",
        template="plotly_white",
    )
    insight = f"Stacked categorical breakdown comparing '{c1}' and '{c2}'."
    return MultivariateResponse(columns=req.columns, figure=json.loads(fig.to_json()), insight=insight)
