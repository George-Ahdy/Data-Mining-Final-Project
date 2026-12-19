"""Dataset validation, parsing, Data Explorer summary, and Dashboard chart generation."""

import io
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from app.schemas.data import (
    ColumnInfo,
    DashboardKPIs,
    DashboardResponse,
    DatasetSummaryResponse,
)

ALLOWED_DATA_EXTENSIONS = {".csv", ".xlsx", ".xls"}
_ZIP_MAGIC = (b"PK\x03\x04", b"PK\x05\x06")
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_BINARY_PREFIXES = (_ZIP_MAGIC[0], _ZIP_MAGIC[1], _OLE2_MAGIC, b"%PDF", b"\x89PNG", b"\xff\xd8\xff", b"MZ")


class DataValidationError(Exception):
    """Raised when an uploaded dataset fails validation or parsing."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _to_json_safe(value: Any) -> Any:
    """Convert pandas/numpy values to JSON-serializable Python primitives."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (bool,)):
        return bool(value)
    if isinstance(value, (int,)):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, 6)
    if hasattr(value, "item"):
        return _to_json_safe(value.item())
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _records_to_json_safe(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame rows to a list of JSON-safe dicts."""
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        records.append({str(k): _to_json_safe(v) for k, v in row.items()})
    return records


def _describe_to_json_safe(desc_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Convert a DataFrame.describe() result to a nested JSON-safe dict."""
    result: dict[str, dict[str, Any]] = {}
    for col in desc_df.columns:
        result[str(col)] = {
            str(stat): _to_json_safe(val) for stat, val in desc_df[col].items()
        }
    return result


def _validate_size_and_extension(filename: str, content: bytes, max_upload_mb: int) -> str:
    """Validate file extension and byte size limits."""
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_DATA_EXTENSIONS:
        raise DataValidationError(
            f"Unsupported file type '{ext or 'unknown'}'. Allowed types: .csv, .xlsx, .xls.",
            status_code=400,
        )
    if not content:
        raise DataValidationError("Uploaded file is empty.", status_code=400)

    max_bytes = max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise DataValidationError(
            f"File exceeds the maximum allowed size of {max_upload_mb} MB.",
            status_code=413,
        )
    return ext


def _validate_excel_content(ext: str, content: bytes) -> pd.ExcelFile:
    """Validate Excel file magic bytes and open via pandas ExcelFile."""
    if ext == ".xlsx":
        if not content.startswith(_ZIP_MAGIC):
            raise DataValidationError(
                "Invalid .xlsx file content. The file does not appear to be a valid Excel workbook.",
                status_code=400,
            )
        engine = "openpyxl"
    else:
        if not content.startswith(_OLE2_MAGIC):
            raise DataValidationError(
                "Invalid .xls file content. The file does not appear to be a valid legacy Excel workbook.",
                status_code=400,
            )
        engine = "xlrd"

    try:
        return pd.ExcelFile(io.BytesIO(content), engine=engine)
    except Exception as exc:
        raise DataValidationError(
            f"Could not read Excel workbook: {exc}",
            status_code=400,
        ) from exc


def _validate_and_parse_csv(content: bytes) -> pd.DataFrame:
    """Validate CSV text content and parse into a DataFrame."""
    if b"\x00" in content or any(content.startswith(prefix) for prefix in _BINARY_PREFIXES):
        raise DataValidationError(
            "Invalid CSV content. Binary files cannot be uploaded as CSV.",
            status_code=400,
        )

    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            decoded = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None or not decoded.strip():
        raise DataValidationError("CSV file is empty or cannot be decoded as text.", status_code=400)

    try:
        df = pd.read_csv(io.StringIO(decoded))
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("CSV file contains no columns or rows.", status_code=400) from exc
    except Exception as exc:
        raise DataValidationError(f"Malformed CSV file: {exc}", status_code=400) from exc

    if df.shape[1] == 0:
        raise DataValidationError("CSV file contains no columns.", status_code=400)
    return df


def list_excel_sheets(filename: str, content: bytes, max_upload_mb: int) -> list[str]:
    """Validate an Excel upload and return its sheet names."""
    ext = _validate_size_and_extension(filename, content, max_upload_mb)
    if ext not in {".xlsx", ".xls"}:
        raise DataValidationError("Sheet inspection is only supported for .xlsx and .xls files.", status_code=400)
    excel_file = _validate_excel_content(ext, content)
    if not excel_file.sheet_names:
        raise DataValidationError("Excel workbook contains no sheets.", status_code=400)
    return [str(name) for name in excel_file.sheet_names]


def validate_and_parse_upload(
    filename: str,
    content: bytes,
    max_upload_mb: int,
    sheet_name: str | None = None,
) -> tuple[pd.DataFrame, str | None, list[str]]:
    """Validate uploaded CSV/Excel file by content and parse into a DataFrame."""
    ext = _validate_size_and_extension(filename, content, max_upload_mb)

    if ext == ".csv":
        df = _validate_and_parse_csv(content)
        return df, None, []

    excel_file = _validate_excel_content(ext, content)
    sheets = [str(s) for s in excel_file.sheet_names]
    if not sheets:
        raise DataValidationError("Excel workbook contains no sheets.", status_code=400)

    selected_sheet = sheet_name if sheet_name is not None else sheets[0]
    if selected_sheet not in sheets:
        raise DataValidationError(
            f"Sheet '{selected_sheet}' not found. Available sheets: {', '.join(sheets)}.",
            status_code=400,
        )

    try:
        engine = "openpyxl" if ext == ".xlsx" else "xlrd"
        df = pd.read_excel(io.BytesIO(content), sheet_name=selected_sheet, engine=engine)
    except Exception as exc:
        raise DataValidationError(
            f"Failed to parse sheet '{selected_sheet}': {exc}",
            status_code=400,
        ) from exc

    if df.shape[1] == 0 or df.empty:
        raise DataValidationError(
            f"Sheet '{selected_sheet}' contains no data.",
            status_code=400,
        )

    return df, selected_sheet, sheets


def split_column_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Partition DataFrame columns into numeric and categorical lists."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric_cols.append(str(col))
        else:
            categorical_cols.append(str(col))
    return numeric_cols, categorical_cols


def build_explorer_summary(
    df: pd.DataFrame,
    filename: str,
    sheet_name: str | None = None,
    n_rows: int = 10,
) -> DatasetSummaryResponse:
    """Build complete Data Explorer summary for any uploaded DataFrame."""
    rows, cols = df.shape
    n_rows = max(1, min(n_rows, 100))
    numeric_cols, categorical_cols = split_column_types(df)

    column_details: list[ColumnInfo] = []
    for col in df.columns:
        col_str = str(col)
        missing_count = int(df[col].isna().sum())
        missing_pct = round((missing_count / rows) * 100, 2) if rows > 0 else 0.0
        kind = "numeric" if col_str in numeric_cols else "categorical"
        column_details.append(
            ColumnInfo(
                name=col_str,
                dtype=str(df[col].dtype),
                kind=kind,
                missing_count=missing_count,
                missing_pct=missing_pct,
                unique_count=int(df[col].nunique(dropna=True)),
            )
        )

    total_cells = rows * cols
    total_missing = int(df.isna().sum().sum())
    overall_missing_pct = round((total_missing / total_cells) * 100, 2) if total_cells > 0 else 0.0
    duplicate_rows = int(df.duplicated().sum())
    memory_usage_kb = round(float(df.memory_usage(deep=True).sum()) / 1024.0, 2)

    describe_numeric = (
        _describe_to_json_safe(df[numeric_cols].describe()) if numeric_cols else {}
    )
    describe_categorical = (
        _describe_to_json_safe(df[categorical_cols].astype("object").describe())
        if categorical_cols
        else {}
    )

    return DatasetSummaryResponse(
        filename=filename,
        sheet_name=sheet_name,
        rows=rows,
        columns=cols,
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        column_details=column_details,
        total_missing=total_missing,
        missing_pct=overall_missing_pct,
        duplicate_rows=duplicate_rows,
        memory_usage_kb=memory_usage_kb,
        describe_numeric=describe_numeric,
        describe_categorical=describe_categorical,
        head_rows=_records_to_json_safe(df.head(n_rows)),
        tail_rows=_records_to_json_safe(df.tail(n_rows)),
    )


def build_dashboard(
    df: pd.DataFrame,
    filename: str,
    sheet_name: str | None = None,
) -> DashboardResponse:
    """Build Dashboard KPIs and Plotly figure JSONs for missing values and dtypes."""
    rows, cols = df.shape
    numeric_cols, categorical_cols = split_column_types(df)
    total_cells = rows * cols
    total_missing = int(df.isna().sum().sum())
    missing_pct = round((total_missing / total_cells) * 100, 2) if total_cells > 0 else 0.0
    duplicate_rows = int(df.duplicated().sum())

    kpis = DashboardKPIs(
        rows=rows,
        columns=cols,
        missing_pct=missing_pct,
        duplicate_rows=duplicate_rows,
        numeric_count=len(numeric_cols),
        categorical_count=len(categorical_cols),
    )

    missing_series = df.isna().sum().sort_values(ascending=False)
    missing_fig = go.Figure(
        data=[
            go.Bar(
                x=[str(c) for c in missing_series.index],
                y=[int(v) for v in missing_series.values],
                marker_color="#0d6efd",
            )
        ]
    )
    missing_fig.update_layout(
        title="Missing Values per Column",
        xaxis_title="Column",
        yaxis_title="Missing Count",
        margin={"l": 50, "r": 20, "t": 50, "b": 80},
        template="plotly_white",
    )

    dtype_counts = df.dtypes.astype(str).value_counts()
    dtype_fig = go.Figure(
        data=[
            go.Pie(
                labels=[str(k) for k in dtype_counts.index],
                values=[int(v) for v in dtype_counts.values],
                hole=0.4,
            )
        ]
    )
    dtype_fig.update_layout(
        title="Data Type Distribution",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        template="plotly_white",
    )

    return DashboardResponse(
        filename=filename,
        sheet_name=sheet_name,
        kpis=kpis,
        missing_chart=json.loads(missing_fig.to_json()),
        dtype_chart=json.loads(dtype_fig.to_json()),
    )
