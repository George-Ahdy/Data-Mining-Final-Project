"""Interactive Visualization builder and HTML export service."""

import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from app.schemas.viz import ChartBuildRequest, ChartBuildResponse, FilterSpec
from app.services.data_service import split_column_types


class VizValidationError(Exception):
    """Raised when a chart request has invalid columns, filters, or incompatible types."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _is_numeric(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))


def _require_col(df: pd.DataFrame, col: str | None, role: str) -> str:
    if not col:
        raise VizValidationError(f"{role} column is required for this chart type.")
    if col not in df.columns:
        raise VizValidationError(f"Column '{col}' does not exist in the dataset.")
    return col


def _require_numeric(df: pd.DataFrame, col: str, role: str) -> None:
    if not _is_numeric(df[col]):
        raise VizValidationError(
            f"{role} column '{col}' must be numeric for this chart type (found dtype '{df[col].dtype}')."
        )


def _apply_filters(df: pd.DataFrame, filters: FilterSpec) -> pd.DataFrame:
    """Apply numeric range and categorical value filters to the working DataFrame."""
    filtered = df.copy()
    for col, bounds in filters.numeric_ranges.items():
        if col not in filtered.columns:
            raise VizValidationError(f"Filter column '{col}' does not exist.")
        if not _is_numeric(filtered[col]):
            raise VizValidationError(f"Numeric range filter cannot be applied to non-numeric column '{col}'.")
        if len(bounds) != 2:
            raise VizValidationError(f"Numeric range for '{col}' must contain [min, max].")
        low, high = bounds[0], bounds[1]
        if low is not None:
            filtered = filtered[filtered[col] >= low]
        if high is not None:
            filtered = filtered[filtered[col] <= high]

    for col, allowed in filters.categorical_values.items():
        if col not in filtered.columns:
            raise VizValidationError(f"Filter column '{col}' does not exist.")
        if allowed:
            allowed_str = {str(v) for v in allowed}
            filtered = filtered[filtered[col].astype(str).isin(allowed_str)]

    if filtered.empty:
        raise VizValidationError("No rows match the selected filters.")
    return filtered


def build_chart(df: pd.DataFrame, req: ChartBuildRequest, random_state: int = 42) -> ChartBuildResponse:
    """Build a Plotly figure JSON and one-line insight for the requested chart type."""
    if df.empty:
        raise VizValidationError("Dataset is empty; cannot build visualization.")

    rows_before = int(len(df))
    work = _apply_filters(df, req.filters)
    rows_after = int(len(work))

    if req.color_column:
        _require_col(work, req.color_column, "Color/Group")

    ctype = req.chart_type
    fig = go.Figure()
    insight = ""

    if ctype == "histogram":
        x_col = _require_col(work, req.x_column, "X")
        _require_numeric(work, x_col, "X")
        if req.color_column:
            groups = work[req.color_column].dropna().astype(str).value_counts().head(10).index.tolist()
            for g in groups:
                vals = work.loc[work[req.color_column].astype(str) == g, x_col].dropna().tolist()
                fig.add_trace(go.Histogram(x=vals, name=g, opacity=0.7))
            fig.update_layout(barmode="overlay")
        else:
            fig.add_trace(go.Histogram(x=work[x_col].dropna().tolist(), marker_color="#0d6efd", name=x_col))
        s = work[x_col].dropna()
        if s.empty:
            raise VizValidationError(f"Column '{x_col}' has no non-null values.")
        title = req.title or f"Histogram of {x_col}"
        fig.update_layout(title=title, xaxis_title=x_col, yaxis_title="Count", template="plotly_white")
        insight = f"'{x_col}' has mean {round(float(s.mean()), 3)} and median {round(float(s.median()), 3)} across {len(s)} values."

    elif ctype == "bar":
        x_col = _require_col(work, req.x_column, "X")
        y_col = _require_col(work, req.y_column, "Y")
        _require_numeric(work, y_col, "Y")
        top_x = work[x_col].dropna().astype(str).value_counts().head(25).index.tolist()
        sub = work[work[x_col].astype(str).isin(top_x)]
        if sub.empty:
            raise VizValidationError("No non-null rows available for bar chart.")
        if req.color_column:
            top_c = sub[req.color_column].dropna().astype(str).value_counts().head(8).index.tolist()
            for c_val in top_c:
                g_sub = sub[sub[req.color_column].astype(str) == c_val]
                agg = g_sub.groupby(g_sub[x_col].astype(str))[y_col].mean()
                fig.add_trace(go.Bar(x=list(agg.index), y=[round(float(v), 4) for v in agg.values], name=c_val))
            fig.update_layout(barmode="group")
        else:
            agg = sub.groupby(sub[x_col].astype(str))[y_col].mean().sort_values(ascending=False)
            fig.add_trace(go.Bar(x=list(agg.index), y=[round(float(v), 4) for v in agg.values], marker_color="#0d6efd"))
        overall_agg = sub.groupby(sub[x_col].astype(str))[y_col].mean()
        title = req.title or f"Mean {y_col} by {x_col}"
        fig.update_layout(title=title, xaxis_title=x_col, yaxis_title=f"Mean {y_col}", template="plotly_white")
        insight = f"Highest mean '{y_col}' is in '{overall_agg.idxmax()}' ({round(float(overall_agg.max()), 3)})."

    elif ctype == "pie":
        x_col = _require_col(work, req.x_column, "Category")
        if req.y_column:
            _require_col(work, req.y_column, "Values")
            _require_numeric(work, req.y_column, "Values")
            grouped = work.groupby(work[x_col].astype(str))[req.y_column].sum().sort_values(ascending=False).head(15)
            labels = [str(k) for k in grouped.index]
            values = [float(v) for v in grouped.values]
        else:
            vc = work[x_col].dropna().astype(str).value_counts().head(15)
            labels = [str(k) for k in vc.index]
            values = [int(v) for v in vc.values]
        if not labels:
            raise VizValidationError(f"Column '{x_col}' has no non-null values.")
        fig.add_trace(go.Pie(labels=labels, values=values, hole=0.3))
        title = req.title or f"Distribution of {x_col}"
        fig.update_layout(title=title, template="plotly_white")
        total = sum(values)
        top_pct = round((values[0] / total) * 100, 1) if total > 0 else 0.0
        insight = f"Largest slice is '{labels[0]}' accounting for {top_pct}% of the displayed total."

    elif ctype == "box":
        y_col = req.y_column or req.x_column
        y_col = _require_col(work, y_col, "Y")
        _require_numeric(work, y_col, "Y")
        group_col = req.color_column or (req.x_column if req.x_column and req.x_column != y_col else None)
        if group_col:
            _require_col(work, group_col, "Group")
            top_g = work[group_col].dropna().astype(str).value_counts().head(12).index.tolist()
            for g in top_g:
                vals = work.loc[work[group_col].astype(str) == g, y_col].dropna().tolist()
                fig.add_trace(go.Box(y=vals, name=g))
            title = req.title or f"Box Plot of {y_col} by {group_col}"
            fig.update_layout(title=title, xaxis_title=group_col, yaxis_title=y_col, template="plotly_white")
        else:
            fig.add_trace(go.Box(y=work[y_col].dropna().tolist(), name=y_col))
            title = req.title or f"Box Plot of {y_col}"
            fig.update_layout(title=title, xaxis_title=y_col, yaxis_title="Value", template="plotly_white")
        s = work[y_col].dropna()
        insight = f"'{y_col}' has median {round(float(s.median()), 3)} (IQR: {round(float(s.quantile(0.75) - s.quantile(0.25)), 3)})."

    elif ctype == "scatter":
        x_col = _require_col(work, req.x_column, "X")
        y_col = _require_col(work, req.y_column, "Y")
        _require_numeric(work, x_col, "X")
        _require_numeric(work, y_col, "Y")
        sub = work[[x_col, y_col] + ([req.color_column] if req.color_column else [])].dropna(subset=[x_col, y_col])
        if sub.empty:
            raise VizValidationError("No non-null pairs available for scatter plot.")
        if len(sub) > req.max_points:
            sub = sub.sample(n=req.max_points, random_state=random_state)

        if req.color_column:
            if _is_numeric(sub[req.color_column]):
                fig.add_trace(
                    go.Scatter(
                        x=sub[x_col].tolist(),
                        y=sub[y_col].tolist(),
                        mode="markers",
                        marker={"color": sub[req.color_column].tolist(), "colorscale": "Viridis", "showscale": True},
                    )
                )
            else:
                for g in sub[req.color_column].astype(str).value_counts().head(10).index.tolist():
                    g_sub = sub[sub[req.color_column].astype(str) == g]
                    fig.add_trace(go.Scatter(x=g_sub[x_col].tolist(), y=g_sub[y_col].tolist(), mode="markers", name=g))
        else:
            fig.add_trace(go.Scatter(x=sub[x_col].tolist(), y=sub[y_col].tolist(), mode="markers", name="Points"))

        corr_v = sub[x_col].corr(sub[y_col])
        r_str = f"{round(float(corr_v), 3)}" if not pd.isna(corr_v) else "undefined"
        title = req.title or f"{y_col} vs {x_col}"
        fig.update_layout(title=title, xaxis_title=x_col, yaxis_title=y_col, template="plotly_white")
        insight = f"Scatter plot of '{y_col}' vs '{x_col}' ({len(sub)} points, Pearson r = {r_str})."

    elif ctype == "line":
        x_col = _require_col(work, req.x_column, "X")
        y_col = _require_col(work, req.y_column, "Y")
        _require_numeric(work, y_col, "Y")
        sub = work[[x_col, y_col] + ([req.color_column] if req.color_column else [])].dropna(subset=[x_col, y_col])
        if sub.empty:
            raise VizValidationError("No non-null rows available for line chart.")
        sub = sub.sort_values(by=x_col).head(req.max_points)

        if req.color_column:
            for g in sub[req.color_column].astype(str).value_counts().head(8).index.tolist():
                g_sub = sub[sub[req.color_column].astype(str) == g]
                fig.add_trace(go.Scatter(x=g_sub[x_col].astype(str).tolist() if not _is_numeric(g_sub[x_col]) else g_sub[x_col].tolist(), y=g_sub[y_col].tolist(), mode="lines+markers", name=g))
        else:
            x_vals = sub[x_col].tolist() if _is_numeric(sub[x_col]) else sub[x_col].astype(str).tolist()
            fig.add_trace(go.Scatter(x=x_vals, y=sub[y_col].tolist(), mode="lines+markers", name=y_col))

        delta = float(sub[y_col].iloc[-1] - sub[y_col].iloc[0])
        direction = "increases" if delta > 0 else ("decreases" if delta < 0 else "remains flat")
        title = req.title or f"{y_col} over {x_col}"
        fig.update_layout(title=title, xaxis_title=x_col, yaxis_title=y_col, template="plotly_white")
        insight = f"'{y_col}' {direction} by {round(delta, 3)} from start to end of '{x_col}'."

    elif ctype == "heatmap":
        numeric_cols, _ = split_column_types(work)
        if len(numeric_cols) < 2:
            raise VizValidationError("Correlation heatmap requires at least 2 numeric columns.")
        cols_to_use = numeric_cols[:25]
        corr = work[cols_to_use].corr(method="pearson")
        z_vals = [[None if pd.isna(v) else round(float(v), 3) for v in row] for row in corr.values]
        fig.add_trace(
            go.Heatmap(
                z=z_vals,
                x=cols_to_use,
                y=cols_to_use,
                colorscale="RdBu",
                zmin=-1,
                zmax=1,
            )
        )
        title = req.title or "Correlation Heatmap (Pearson)"
        fig.update_layout(title=title, xaxis_title="Features", yaxis_title="Features", template="plotly_white")

        best_pair = None
        best_abs = -1.0
        for i in range(len(cols_to_use)):
            for j in range(i + 1, len(cols_to_use)):
                val = corr.iloc[i, j]
                if not pd.isna(val) and abs(float(val)) > best_abs:
                    best_abs = abs(float(val))
                    best_pair = (cols_to_use[i], cols_to_use[j], round(float(val), 3))
        insight = (
            f"Strongest correlation is between '{best_pair[0]}' and '{best_pair[1]}' (r = {best_pair[2]})."
            if best_pair
            else "Correlation heatmap computed."
        )

    elif ctype == "count":
        x_col = _require_col(work, req.x_column, "X")
        top_x = work[x_col].dropna().astype(str).value_counts().head(25).index.tolist()
        if not top_x:
            raise VizValidationError(f"Column '{x_col}' has no non-null values.")
        sub = work[work[x_col].astype(str).isin(top_x)]
        if req.color_column:
            top_c = sub[req.color_column].dropna().astype(str).value_counts().head(8).index.tolist()
            for c_val in top_c:
                c_sub = sub[sub[req.color_column].astype(str) == c_val]
                vc = c_sub[x_col].astype(str).value_counts().reindex(top_x, fill_value=0)
                fig.add_trace(go.Bar(x=top_x, y=[int(v) for v in vc.values], name=c_val))
            fig.update_layout(barmode="group")
        else:
            vc = sub[x_col].astype(str).value_counts()
            fig.add_trace(go.Bar(x=[str(k) for k in vc.index], y=[int(v) for v in vc.values], marker_color="#198754"))
        top_val = work[x_col].dropna().astype(str).value_counts().index[0]
        top_cnt = int(work[x_col].dropna().astype(str).value_counts().iloc[0])
        title = req.title or f"Count Plot of {x_col}"
        fig.update_layout(title=title, xaxis_title=x_col, yaxis_title="Count", template="plotly_white")
        insight = f"Most frequent value in '{x_col}' is '{top_val}' ({top_cnt} rows)."

    return ChartBuildResponse(
        chart_type=ctype,
        rows_before_filter=rows_before,
        rows_after_filter=rows_after,
        figure=json.loads(fig.to_json()),
        insight=insight,
    )


def export_chart_html(figure_dict: dict[str, Any], title: str = "chart") -> str:
    """Render a Plotly figure dict as a standalone interactive HTML document."""
    try:
        fig = go.Figure(figure_dict)
    except Exception as exc:
        raise VizValidationError(f"Invalid figure payload for HTML export: {exc}") from exc
    return fig.to_html(full_html=True, include_plotlyjs="cdn")
