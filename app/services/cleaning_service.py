"""Dataset-independent Data Cleaning service operating on the working DataFrame."""

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.schemas.cleaning import (
    CategoricalCleanRequest,
    CleaningLogEntry,
    CleaningStateResponse,
    DtypeConversionRequest,
    DuplicateRemoveRequest,
    MissingValueRequest,
    OutlierRequest,
)
from app.services.data_service import _records_to_json_safe, split_column_types


class CleaningValidationError(Exception):
    """Raised when a cleaning operation is invalid for the target column or parameters."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _validate_column(df: pd.DataFrame, column: str) -> None:
    """Ensure the requested column exists in the DataFrame."""
    if column not in df.columns:
        raise CleaningValidationError(f"Column '{column}' does not exist in the dataset.")


def _is_numeric_col(series: pd.Series) -> bool:
    """Return True if series is numeric (excluding boolean)."""
    return bool(pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))


def _total_missing(df: pd.DataFrame) -> int:
    """Return total missing cell count across the DataFrame."""
    return int(df.isna().sum().sum())


def build_cleaning_state(
    df: pd.DataFrame,
    filename: str,
    history: list[dict[str, Any]],
) -> CleaningStateResponse:
    """Build current dataset state, duplicate preview, and cleaning history for the UI/API."""
    numeric_cols, _ = split_column_types(df)
    dup_mask = df.duplicated(keep=False)
    dup_count = int(df.duplicated().sum())
    dup_preview = _records_to_json_safe(df[dup_mask].head(10)) if dup_count > 0 else []

    return CleaningStateResponse(
        filename=filename,
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        total_missing=_total_missing(df),
        duplicate_count=dup_count,
        duplicate_preview=dup_preview,
        column_names=[str(c) for c in df.columns],
        numeric_columns=numeric_cols,
        column_dtypes={str(c): str(df[c].dtype) for c in df.columns},
        column_missing={str(c): int(df[c].isna().sum()) for c in df.columns},
        history=[CleaningLogEntry(**entry) for entry in history],
    )


def handle_missing_values(
    df: pd.DataFrame,
    req: MissingValueRequest,
) -> tuple[pd.DataFrame, CleaningLogEntry]:
    """Apply a user-selected missing-value strategy to a specific column."""
    _validate_column(df, req.column)
    col = req.column
    working = df.copy()
    rows_before = int(working.shape[0])
    missing_before = _total_missing(working)
    col_missing_before = int(working[col].isna().sum())

    if req.strategy == "drop_rows":
        working = working.dropna(subset=[col]).reset_index(drop=True)
        affected = rows_before - int(working.shape[0])
        msg = f"Dropped {affected} row(s) with missing values in '{col}'."
    elif req.strategy == "drop_columns":
        if working.shape[1] <= 1:
            raise CleaningValidationError("Cannot drop the only remaining column in the dataset.")
        working = working.drop(columns=[col])
        affected = col_missing_before
        msg = f"Dropped column '{col}' ({col_missing_before} missing cell(s))."
    elif req.strategy in {"mean", "median"}:
        if not _is_numeric_col(working[col]):
            raise CleaningValidationError(
                f"Strategy '{req.strategy}' is only valid for numeric columns; '{col}' has dtype '{working[col].dtype}'."
            )
        if working[col].dropna().empty:
            raise CleaningValidationError(
                f"Cannot compute {req.strategy} for '{col}': column contains only missing values."
            )
        fill_val = float(working[col].mean()) if req.strategy == "mean" else float(working[col].median())
        working[col] = working[col].fillna(fill_val)
        affected = col_missing_before
        msg = f"Imputed {affected} missing value(s) in '{col}' with {req.strategy} ({round(fill_val, 4)})."
    elif req.strategy == "mode":
        non_null = working[col].dropna()
        if non_null.empty:
            raise CleaningValidationError(
                f"Cannot compute mode for '{col}': column contains only missing values."
            )
        mode_val = non_null.mode().iloc[0]
        working[col] = working[col].fillna(mode_val)
        affected = col_missing_before
        msg = f"Imputed {affected} missing value(s) in '{col}' with mode ({mode_val})."
    elif req.strategy == "constant":
        if req.constant_value is None or (isinstance(req.constant_value, str) and req.constant_value == ""):
            raise CleaningValidationError("A non-empty constant_value must be provided for constant imputation.")
        fill_val: Any = req.constant_value
        if _is_numeric_col(working[col]) and not isinstance(fill_val, (int, float)):
            try:
                fill_val = float(fill_val) if "." in str(fill_val) else int(fill_val)
            except ValueError as exc:
                raise CleaningValidationError(
                    f"Constant value '{req.constant_value}' is not valid for numeric column '{col}'."
                ) from exc
        working[col] = working[col].fillna(fill_val)
        affected = col_missing_before
        msg = f"Imputed {affected} missing value(s) in '{col}' with constant '{fill_val}'."
    elif req.strategy == "ffill":
        working[col] = working[col].ffill()
        col_missing_after = int(working[col].isna().sum())
        affected = col_missing_before - col_missing_after
        msg = f"Forward-filled {affected} missing value(s) in '{col}' ({col_missing_after} leading missing remain)."
    else:
        raise CleaningValidationError(f"Unsupported missing-value strategy '{req.strategy}'.")

    rows_after = int(working.shape[0])
    missing_after = _total_missing(working)
    entry = CleaningLogEntry(
        operation="missing_values",
        columns=[col],
        method=req.strategy,
        parameters={"constant_value": req.constant_value} if req.strategy == "constant" else {},
        timestamp=_now_iso(),
        rows_before=rows_before,
        rows_after=rows_after,
        missing_before=missing_before,
        missing_after=missing_after,
        affected_count=affected,
        details={
            "column_missing_before": col_missing_before,
            "column_missing_after": 0 if req.strategy == "drop_columns" else int(working[col].isna().sum()),
        },
        message=msg,
    )
    return working, entry


def remove_duplicates(
    df: pd.DataFrame,
    req: DuplicateRemoveRequest,
) -> tuple[pd.DataFrame, CleaningLogEntry]:
    """Remove duplicate rows from the working DataFrame."""
    subset = req.subset if req.subset else None
    if subset:
        for col in subset:
            _validate_column(df, col)

    working = df.copy()
    rows_before = int(working.shape[0])
    missing_before = _total_missing(working)
    keep_arg: str | bool = False if req.keep == "false" else req.keep

    working = working.drop_duplicates(subset=subset, keep=keep_arg).reset_index(drop=True)
    rows_after = int(working.shape[0])
    missing_after = _total_missing(working)
    removed = rows_before - rows_after

    entry = CleaningLogEntry(
        operation="remove_duplicates",
        columns=subset if subset else [str(c) for c in df.columns],
        method=f"keep={req.keep}",
        parameters={"subset": subset, "keep": req.keep},
        timestamp=_now_iso(),
        rows_before=rows_before,
        rows_after=rows_after,
        missing_before=missing_before,
        missing_after=missing_after,
        affected_count=removed,
        details={"duplicates_removed": removed},
        message=f"Removed {removed} duplicate row(s) ({rows_before} -> {rows_after} rows).",
    )
    return working, entry


def convert_column_dtype(
    df: pd.DataFrame,
    req: DtypeConversionRequest,
) -> tuple[pd.DataFrame, CleaningLogEntry]:
    """Convert a column to numeric, category, datetime, or string with explicit error reporting."""
    _validate_column(df, req.column)
    col = req.column
    working = df.copy()
    rows_before = int(working.shape[0])
    missing_before = _total_missing(working)
    dtype_before = str(working[col].dtype)

    non_null = working[col].dropna()
    total_non_null = int(len(non_null))

    if req.target_dtype == "numeric":
        converted_non_null = pd.to_numeric(non_null, errors="coerce")
        failed_mask = converted_non_null.isna()
        failed_count = int(failed_mask.sum())
        converted_count = total_non_null - failed_count
        if failed_count > 0 and req.on_error == "fail":
            samples = [str(v) for v in non_null[failed_mask].head(3).tolist()]
            raise CleaningValidationError(
                f"Cannot convert '{col}' to numeric: {converted_count} value(s) valid, {failed_count} failed (e.g. {', '.join(samples)}). Use on_error='coerce' to set invalid values to missing."
            )
        working[col] = pd.to_numeric(working[col], errors="coerce")
    elif req.target_dtype == "datetime":
        converted_non_null = pd.to_datetime(non_null, errors="coerce")
        failed_mask = converted_non_null.isna()
        failed_count = int(failed_mask.sum())
        converted_count = total_non_null - failed_count
        if failed_count > 0 and req.on_error == "fail":
            samples = [str(v) for v in non_null[failed_mask].head(3).tolist()]
            raise CleaningValidationError(
                f"Cannot convert '{col}' to datetime: {converted_count} value(s) valid, {failed_count} failed (e.g. {', '.join(samples)}). Use on_error='coerce' to set invalid values to missing."
            )
        working[col] = pd.to_datetime(working[col], errors="coerce")
    elif req.target_dtype == "category":
        working[col] = working[col].astype("category")
        converted_count = total_non_null
        failed_count = 0
    elif req.target_dtype == "string":
        working[col] = working[col].where(working[col].isna(), working[col].astype(str))
        converted_count = total_non_null
        failed_count = 0
    else:
        raise CleaningValidationError(f"Unsupported target dtype '{req.target_dtype}'.")

    rows_after = int(working.shape[0])
    missing_after = _total_missing(working)
    dtype_after = str(working[col].dtype)

    entry = CleaningLogEntry(
        operation="dtype_conversion",
        columns=[col],
        method=req.target_dtype,
        parameters={"on_error": req.on_error},
        timestamp=_now_iso(),
        rows_before=rows_before,
        rows_after=rows_after,
        missing_before=missing_before,
        missing_after=missing_after,
        affected_count=converted_count,
        details={
            "dtype_before": dtype_before,
            "dtype_after": dtype_after,
            "converted_count": converted_count,
            "failed_count": failed_count,
        },
        message=f"Converted '{col}' from {dtype_before} to {dtype_after} ({converted_count} converted, {failed_count} failed).",
    )
    return working, entry


def handle_outliers(
    df: pd.DataFrame,
    req: OutlierRequest,
) -> tuple[pd.DataFrame, CleaningLogEntry]:
    """Detect and optionally remove or cap outliers in a numeric column using IQR or Z-score."""
    _validate_column(df, req.column)
    col = req.column
    working = df.copy()
    if not _is_numeric_col(working[col]):
        raise CleaningValidationError(
            f"Outlier detection only applies to numeric columns; '{col}' has dtype '{working[col].dtype}'."
        )

    threshold = req.threshold if req.threshold is not None else (1.5 if req.method == "iqr" else 3.0)
    if threshold <= 0:
        raise CleaningValidationError("Outlier threshold must be greater than 0.")

    rows_before = int(working.shape[0])
    missing_before = _total_missing(working)
    non_null = working[col].dropna()

    note = ""
    if len(non_null) < 3:
        outlier_mask = pd.Series(False, index=working.index)
        lower_bound = float(non_null.min()) if not non_null.empty else None
        upper_bound = float(non_null.max()) if not non_null.empty else None
        note = "Dataset has fewer than 3 non-null values; 0 outliers flagged."
    elif req.method == "iqr":
        q1 = float(non_null.quantile(0.25))
        q3 = float(non_null.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        if iqr == 0 and non_null.nunique() <= 1:
            outlier_mask = pd.Series(False, index=working.index)
            note = "Constant column (IQR = 0); 0 outliers detected."
        else:
            outlier_mask = working[col].notna() & ((working[col] < lower_bound) | (working[col] > upper_bound))
    else:
        mean_val = float(non_null.mean())
        std_val = float(non_null.std(ddof=0))
        if std_val == 0 or np.isnan(std_val):
            outlier_mask = pd.Series(False, index=working.index)
            lower_bound = mean_val
            upper_bound = mean_val
            note = "Zero standard deviation; 0 outliers detected."
        else:
            lower_bound = mean_val - threshold * std_val
            upper_bound = mean_val + threshold * std_val
            z_scores = (working[col] - mean_val).abs() / std_val
            outlier_mask = working[col].notna() & (z_scores > threshold)

    outliers_detected = int(outlier_mask.sum())

    if req.action == "report":
        affected = 0
        msg = f"Detected {outliers_detected} outlier(s) in '{col}' using {req.method.upper()} (report only)."
    elif req.action == "remove":
        working = working.loc[~outlier_mask].reset_index(drop=True)
        affected = outliers_detected
        msg = f"Removed {affected} outlier row(s) from '{col}' using {req.method.upper()}."
    elif req.action == "cap":
        if outliers_detected > 0 and lower_bound is not None and upper_bound is not None:
            working[col] = working[col].clip(lower=lower_bound, upper=upper_bound)
        affected = outliers_detected
        msg = f"Capped {affected} outlier value(s) in '{col}' to [{round(lower_bound, 4) if lower_bound is not None else 'N/A'}, {round(upper_bound, 4) if upper_bound is not None else 'N/A'}]."
    else:
        raise CleaningValidationError(f"Unsupported outlier action '{req.action}'.")

    if note:
        msg = f"{msg} ({note})"

    rows_after = int(working.shape[0])
    missing_after = _total_missing(working)

    entry = CleaningLogEntry(
        operation="outliers",
        columns=[col],
        method=f"{req.method}:{req.action}",
        parameters={"method": req.method, "action": req.action, "threshold": threshold},
        timestamp=_now_iso(),
        rows_before=rows_before,
        rows_after=rows_after,
        missing_before=missing_before,
        missing_after=missing_after,
        outliers_detected=outliers_detected,
        affected_count=affected,
        details={
            "lower_bound": round(lower_bound, 6) if lower_bound is not None else None,
            "upper_bound": round(upper_bound, 6) if upper_bound is not None else None,
            "note": note,
        },
        message=msg,
    )
    return working, entry


def clean_categorical(
    df: pd.DataFrame,
    req: CategoricalCleanRequest,
) -> tuple[pd.DataFrame, CleaningLogEntry]:
    """Normalize whitespace/case and map or merge categories on a single column."""
    _validate_column(df, req.column)
    col = req.column

    has_mapping = bool(req.mapping)
    has_merge = bool(req.merge_values and req.merge_into is not None and req.merge_into != "")
    if not (req.trim_whitespace or req.lowercase or has_mapping or has_merge):
        raise CleaningValidationError(
            "Select at least one categorical cleaning option (trim, lowercase, mapping, or merge)."
        )

    working = df.copy()
    rows_before = int(working.shape[0])
    missing_before = _total_missing(working)

    original_series = working[col].copy()
    unique_before = int(original_series.nunique(dropna=True))
    counts_before = {str(k): int(v) for k, v in original_series.value_counts(dropna=True).head(15).items()}

    # Convert non-null values to string for text/category operations while preserving nulls.
    series = working[col].astype("object")
    not_null_mask = series.notna()
    series.loc[not_null_mask] = series.loc[not_null_mask].astype(str)

    if req.trim_whitespace:
        series.loc[not_null_mask] = series.loc[not_null_mask].str.strip()
    if req.lowercase:
        series.loc[not_null_mask] = series.loc[not_null_mask].str.lower()
    if has_mapping and req.mapping:
        series.loc[not_null_mask] = series.loc[not_null_mask].replace(req.mapping)
    if has_merge and req.merge_values and req.merge_into is not None:
        merge_map = {val: req.merge_into for val in req.merge_values}
        series.loc[not_null_mask] = series.loc[not_null_mask].replace(merge_map)

    working[col] = series

    # Count cells whose string representation actually changed.
    orig_cmp = original_series.where(original_series.isna(), original_series.astype(str))
    changed_mask = not_null_mask & (orig_cmp != working[col])
    affected = int(changed_mask.sum())

    unique_after = int(working[col].nunique(dropna=True))
    counts_after = {str(k): int(v) for k, v in working[col].value_counts(dropna=True).head(15).items()}

    rows_after = int(working.shape[0])
    missing_after = _total_missing(working)

    entry = CleaningLogEntry(
        operation="categorical_cleaning",
        columns=[col],
        method="normalize_map_merge",
        parameters={
            "trim_whitespace": req.trim_whitespace,
            "lowercase": req.lowercase,
            "mapping": req.mapping,
            "merge_values": req.merge_values,
            "merge_into": req.merge_into,
        },
        timestamp=_now_iso(),
        rows_before=rows_before,
        rows_after=rows_after,
        missing_before=missing_before,
        missing_after=missing_after,
        affected_count=affected,
        details={
            "unique_before": unique_before,
            "unique_after": unique_after,
            "counts_before": counts_before,
            "counts_after": counts_after,
        },
        message=f"Cleaned '{col}': {affected} value(s) updated ({unique_before} -> {unique_after} unique categories).",
    )
    return working, entry


def build_reset_log_entry(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
) -> CleaningLogEntry:
    """Create an audit log entry recording a reset to the original dataset."""
    rows_before = int(df_before.shape[0])
    rows_after = int(df_after.shape[0])
    missing_before = _total_missing(df_before)
    missing_after = _total_missing(df_after)
    return CleaningLogEntry(
        operation="reset",
        columns=[str(c) for c in df_after.columns],
        method="reset_to_original",
        parameters={},
        timestamp=_now_iso(),
        rows_before=rows_before,
        rows_after=rows_after,
        missing_before=missing_before,
        missing_after=missing_after,
        affected_count=abs(rows_before - rows_after),
        details={"reverted_to_original": True},
        message="Reset working dataset to original upload; previous cleaning operations were reverted.",
    )
