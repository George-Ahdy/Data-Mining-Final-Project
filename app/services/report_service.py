"""Export and HTML analysis report generation service for Data Lab."""

from datetime import datetime, timezone
import html
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

from app.schemas.ml_lab import SavedModelInfo
from app.services import data_service, eda_service


class ExportValidationError(Exception):
    """Raised when an export cannot be generated due to missing data or invalid input."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def safe_download_stem(filename: str, fallback: str = "dataset") -> str:
    """Sanitize a filename stem for Content-Disposition headers."""
    stem = Path(filename or fallback).stem
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem).strip("_")
    return cleaned[:60] or fallback


def export_working_dataset_csv(df: pd.DataFrame) -> bytes:
    """Export the current working DataFrame as UTF-8 CSV bytes."""
    if df.empty and df.shape[1] == 0:
        raise ExportValidationError("Working dataset has no columns to export.", status_code=400)
    return df.to_csv(index=False).encode("utf-8")


def export_working_dataset_excel(df: pd.DataFrame, sheet_name: str | None = None) -> bytes:
    """Export the current working DataFrame as an Excel (.xlsx) workbook."""
    if df.empty and df.shape[1] == 0:
        raise ExportValidationError("Working dataset has no columns to export.", status_code=400)
    buf = io.BytesIO()
    safe_sheet = (sheet_name or "Cleaned_Data")[:31]
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=safe_sheet, index=False)
    return buf.getvalue()


def _build_analysis_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build numeric summary, categorical summary, and correlation DataFrames from EDA service."""
    if df.empty:
        raise ExportValidationError("Dataset has 0 rows; analysis results are unavailable.", status_code=404)

    desc = eda_service.compute_descriptive_stats(df)
    num_rows = [
        {"column": col, **stats}
        for col, stats in desc.numeric_stats.items()
    ]
    cat_rows = [
        {"column": col, **stats}
        for col, stats in desc.categorical_stats.items()
    ]
    num_df = pd.DataFrame(num_rows)
    cat_df = pd.DataFrame(cat_rows)

    corr = eda_service.compute_correlation(df, method="pearson")
    if corr.columns and corr.matrix:
        corr_df = pd.DataFrame(corr.matrix, index=corr.columns, columns=corr.columns).reset_index()
        corr_df = corr_df.rename(columns={"index": "column"})
    else:
        corr_df = pd.DataFrame()
    return num_df, cat_df, corr_df


def export_analysis_results_csv(df: pd.DataFrame) -> bytes:
    """Export descriptive analysis summary tables as CSV bytes."""
    num_df, cat_df, _ = _build_analysis_tables(df)
    sections: list[str] = []
    if not num_df.empty:
        sections.append("# Numeric Descriptive Statistics\n" + num_df.to_csv(index=False))
    if not cat_df.empty:
        sections.append("# Categorical Descriptive Statistics\n" + cat_df.to_csv(index=False))
    if not sections:
        raise ExportValidationError("No analysis results available to export.", status_code=404)
    return "\n".join(sections).encode("utf-8")


def export_analysis_results_excel(df: pd.DataFrame) -> bytes:
    """Export numeric summary, categorical summary, and correlation matrix to multi-sheet Excel."""
    num_df, cat_df, corr_df = _build_analysis_tables(df)
    if num_df.empty and cat_df.empty:
        raise ExportValidationError("No analysis results available to export.", status_code=404)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        if not num_df.empty:
            num_df.to_excel(writer, sheet_name="Numeric_Summary", index=False)
        if not cat_df.empty:
            cat_df.to_excel(writer, sheet_name="Categorical_Summary", index=False)
        if not corr_df.empty:
            corr_df.to_excel(writer, sheet_name="Correlation_Matrix", index=False)
    return buf.getvalue()


def export_ml_results_json(
    ml_run: dict[str, Any] | None,
    saved_models: list[SavedModelInfo],
) -> bytes:
    """Export ML model evaluation and comparison results as JSON bytes."""
    if ml_run:
        payload = {
            "problem_type": ml_run.get("problem_type"),
            "target_column": ml_run.get("target_column"),
            "feature_columns": ml_run.get("feature_columns"),
            "comparison_metric": ml_run.get("comparison_metric"),
            "best_model_id": ml_run.get("best_model_id"),
            "best_model_name": ml_run.get("best_model_name"),
            "ensemble_comparison_text": ml_run.get("ensemble_comparison_text"),
            "results": [
                {
                    "model_id": r.get("model_id"),
                    "model_key": r.get("model_key"),
                    "model_name": r.get("model_name"),
                    "category": r.get("category"),
                    "ensemble_family": r.get("ensemble_family"),
                    "metrics": r.get("metrics"),
                    "cv_score_mean": r.get("cv_score_mean"),
                    "cv_score_std": r.get("cv_score_std"),
                    "best_params": r.get("best_params"),
                    "best_cv_score": r.get("best_cv_score"),
                }
                for r in ml_run.get("results", [])
            ],
            "training_settings": ml_run.get("training_settings"),
        }
        return json.dumps(payload, indent=2).encode("utf-8")

    if saved_models:
        return json.dumps([m.model_dump() for m in saved_models], indent=2).encode("utf-8")

    raise ExportValidationError("No ML model evaluation results available to export.", status_code=404)


def export_ml_results_csv(
    ml_run: dict[str, Any] | None,
    saved_models: list[SavedModelInfo],
) -> bytes:
    """Export ML model comparison and evaluation metrics as CSV bytes."""
    rows: list[dict[str, Any]] = []
    if ml_run and ml_run.get("results"):
        best_id = ml_run.get("best_model_id")
        comp_metric = ml_run.get("comparison_metric")
        ptype = ml_run.get("problem_type")
        for r in ml_run["results"]:
            row = {
                "model_id": r.get("model_id"),
                "model_name": r.get("model_name"),
                "category": r.get("category"),
                "ensemble_family": r.get("ensemble_family") or "",
                "problem_type": ptype,
                "comparison_metric": comp_metric,
                "is_best": r.get("model_id") == best_id,
                "cv_score_mean": r.get("cv_score_mean"),
                "cv_score_std": r.get("cv_score_std"),
            }
            for k, v in (r.get("metrics") or {}).items():
                row[k] = v
            rows.append(row)
    elif saved_models:
        for m in saved_models:
            row = {
                "model_id": m.model_id,
                "model_name": m.model_name,
                "problem_type": m.problem_type,
                "created_at": m.created_at,
            }
            for k, v in m.metrics.items():
                row[k] = v
            rows.append(row)
    else:
        raise ExportValidationError("No ML model evaluation results available to export.", status_code=404)

    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def _esc(value: Any) -> str:
    """HTML-escape any user-controlled value safely."""
    return html.escape("" if value is None else str(value), quote=True)


def build_analysis_report_html(
    df: pd.DataFrame,
    meta: dict[str, Any],
    cleaning_log: list[dict[str, Any]],
    prep_config: dict[str, Any] | None,
    ml_run: dict[str, Any] | None,
    saved_models: list[SavedModelInfo],
) -> str:
    """Build a self-contained, HTML-escaped analysis report from session artifacts."""
    filename = meta.get("filename", "dataset")
    sheet_name = meta.get("sheet_name")
    summary = data_service.build_explorer_summary(df, filename=filename, sheet_name=sheet_name, n_rows=5)

    # 1. Dataset summary rows
    col_rows_html = "".join(
        f"<tr><td>{_esc(c.name)}</td><td><code>{_esc(c.dtype)}</code></td>"
        f"<td>{_esc(c.kind)}</td><td>{c.missing_count} ({c.missing_pct}%)</td><td>{c.unique_count}</td></tr>"
        for c in summary.column_details
    )

    # 2. Cleaning log
    if cleaning_log:
        clean_rows_html = "".join(
            f"<tr><td>{_esc(item.get('timestamp'))}</td><td>{_esc(item.get('operation'))}</td>"
            f"<td>{_esc(', '.join(item.get('columns', [])))}</td><td>{_esc(item.get('method'))}</td>"
            f"<td>{item.get('rows_before')} &rarr; {item.get('rows_after')}</td>"
            f"<td>{_esc(item.get('message'))}</td></tr>"
            for item in cleaning_log
        )
        cleaning_section = (
            "<table><thead><tr><th>Timestamp</th><th>Operation</th><th>Columns</th>"
            "<th>Method</th><th>Rows</th><th>Summary</th></tr></thead>"
            f"<tbody>{clean_rows_html}</tbody></table>"
        )
    else:
        cleaning_section = "<p class='muted'>No cleaning operations recorded in this session.</p>"

    # 3. EDA Highlights
    if not df.empty:
        corr = eda_service.compute_correlation(df, method="pearson")
        if corr.strongest_pair:
            sp = corr.strongest_pair
            corr_text = (
                f"Strongest Pearson correlation: <strong>{_esc(sp['col_a'])}</strong> &amp; "
                f"<strong>{_esc(sp['col_b'])}</strong> (r = {_esc(sp['value'])})."
            )
        else:
            corr_text = _esc(corr.note or "Insufficient numeric columns for correlation.")
        eda_section = (
            f"<p>Numeric columns: {len(summary.numeric_columns)} | "
            f"Categorical columns: {len(summary.categorical_columns)} | "
            f"Missing cells: {summary.total_missing} ({summary.missing_pct}%) | "
            f"Duplicate rows: {summary.duplicate_rows}.</p>"
            f"<p>{corr_text}</p>"
        )
    else:
        eda_section = "<p class='muted'>Dataset has 0 rows; EDA highlights unavailable.</p>"

    # 4. Preprocessing configuration
    if prep_config:
        prep_section = f"<pre>{_esc(json.dumps(prep_config, indent=2))}</pre>"
    else:
        prep_section = "<p class='muted'>No saved preprocessing configuration in this session.</p>"

    # 5. ML Model Comparison
    if ml_run and ml_run.get("results"):
        ml_rows = "".join(
            f"<tr><td>{_esc(r.get('model_name'))}"
            f"{' <strong>(Best)</strong>' if r.get('model_id') == ml_run.get('best_model_id') else ''}</td>"
            f"<td>{_esc(r.get('category'))}</td>"
            f"<td><code>{_esc(json.dumps(r.get('metrics', {})))}</code></td>"
            f"<td>{_esc(r.get('cv_score_mean'))}</td></tr>"
            for r in ml_run["results"]
        )
        ml_section = (
            f"<p><strong>Problem Type:</strong> {_esc(ml_run.get('problem_type'))} | "
            f"<strong>Best Metric:</strong> {_esc(ml_run.get('comparison_metric'))} | "
            f"<strong>Best Model:</strong> {_esc(ml_run.get('best_model_name') or 'N/A')}</p>"
            f"<p><em>{_esc(ml_run.get('ensemble_comparison_text'))}</em></p>"
            "<table><thead><tr><th>Model</th><th>Category</th><th>Metrics</th><th>CV Mean</th></tr></thead>"
            f"<tbody>{ml_rows}</tbody></table>"
        )
    elif saved_models:
        ml_rows = "".join(
            f"<tr><td>{_esc(m.model_name)}</td><td>{_esc(m.problem_type)}</td>"
            f"<td><code>{_esc(json.dumps(m.metrics))}</code></td></tr>"
            for m in saved_models
        )
        ml_section = (
            "<table><thead><tr><th>Model</th><th>Problem Type</th><th>Metrics</th></tr></thead>"
            f"<tbody>{ml_rows}</tbody></table>"
        )
    else:
        ml_section = "<p class='muted'>No ML models trained in this session yet.</p>"

    # 6. Conclusion
    conclusion_parts = [
        f"Analyzed dataset <strong>{_esc(filename)}</strong> ({summary.rows} rows &times; {summary.columns} columns).",
        f"Applied {len(cleaning_log)} cleaning log event(s)." if cleaning_log else "No cleaning steps applied.",
    ]
    if ml_run and ml_run.get("best_model_name"):
        conclusion_parts.append(
            f"Best trained model on <strong>{_esc(ml_run.get('comparison_metric'))}</strong>: "
            f"<strong>{_esc(ml_run.get('best_model_name'))}</strong>. "
            f"{_esc(ml_run.get('ensemble_comparison_text'))}"
        )

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Analysis Report — {_esc(filename)}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 2rem auto; max-width: 960px; color: #212529; line-height: 1.5; }}
  h1, h2 {{ color: #0d6efd; border-bottom: 1px solid #dee2e6; padding-bottom: 0.3rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 0.75rem 0 1.5rem; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #dee2e6; padding: 0.45rem 0.6rem; text-align: left; }}
  th {{ background: #f8f9fa; }}
  pre {{ background: #f8f9fa; padding: 0.75rem; border-radius: 4px; overflow-x: auto; font-size: 0.85rem; }}
  .muted {{ color: #6c757d; }}
</style>
</head>
<body>
  <h1>Medical AI Studio — Data Analysis Report</h1>
  <p class="muted">Generated: {_esc(generated_at)} | File: <strong>{_esc(filename)}</strong>{f" (Sheet: {_esc(sheet_name)})" if sheet_name else ""}</p>

  <h2>1. Dataset Summary</h2>
  <p>Dimensions: <strong>{summary.rows} rows &times; {summary.columns} columns</strong> | Memory: {summary.memory_usage_kb} KB</p>
  <table>
    <thead><tr><th>Column</th><th>Dtype</th><th>Kind</th><th>Missing</th><th>Unique</th></tr></thead>
    <tbody>{col_rows_html}</tbody>
  </table>

  <h2>2. Cleaning History</h2>
  {cleaning_section}

  <h2>3. EDA Highlights</h2>
  {eda_section}

  <h2>4. Preprocessing Configuration</h2>
  {prep_section}

  <h2>5. ML Model Comparison &amp; Evaluation</h2>
  {ml_section}

  <h2>6. Conclusion</h2>
  <p>{" ".join(conclusion_parts)}</p>
</body>
</html>"""
