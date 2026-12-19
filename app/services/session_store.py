"""Per-session DataFrame persistence on disk using Parquet with lossless metadata."""

from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

import pandas as pd

DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "sessions"


class SessionStoreError(Exception):
    """Raised when session data cannot be read or written."""


def is_valid_session_id(session_id: str | None) -> bool:
    """Validate that session_id is a canonical UUID4 string to prevent path traversal."""
    if not session_id:
        return False
    try:
        parsed = uuid.UUID(session_id, version=4)
        return str(parsed) == session_id
    except (ValueError, AttributeError):
        return False


def create_session_id() -> str:
    """Generate a new UUID4 session identifier."""
    return str(uuid.uuid4())


def _session_dir(session_id: str, base_dir: Path | None = None) -> Path:
    """Return the validated directory path for a session."""
    if not is_valid_session_id(session_id):
        raise SessionStoreError("Invalid session identifier.")
    root = base_dir or DATA_ROOT
    return root / session_id


def _encode_typed_cell(value: Any) -> str | None:
    """Encode a Python scalar with its exact type tag as JSON for lossless Parquet storage."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, bool):
        return json.dumps({"t": "bool", "v": value})
    if isinstance(value, int):
        return json.dumps({"t": "int", "v": value})
    if isinstance(value, float):
        return json.dumps({"t": "float", "v": value})
    if isinstance(value, pd.Timestamp):
        return json.dumps({"t": "timestamp", "v": value.isoformat()})
    if isinstance(value, datetime):
        return json.dumps({"t": "datetime", "v": value.isoformat()})
    if isinstance(value, date):
        return json.dumps({"t": "date", "v": value.isoformat()})
    if isinstance(value, str):
        return json.dumps({"t": "str", "v": value})
    return json.dumps({"t": "str", "v": str(value)})


def _decode_typed_cell(encoded: Any) -> Any:
    """Decode a typed JSON cell back into its original Python value and type."""
    if encoded is None or pd.isna(encoded):
        return None
    payload = json.loads(encoded)
    tag = payload["t"]
    val = payload["v"]
    if tag == "bool":
        return bool(val)
    if tag == "int":
        return int(val)
    if tag == "float":
        return float(val)
    if tag == "timestamp":
        return pd.Timestamp(val)
    if tag == "datetime":
        return datetime.fromisoformat(val)
    if tag == "date":
        return date.fromisoformat(val)
    return str(val)


def _needs_typed_encoding(series: pd.Series) -> bool:
    """Return True if an object/mixed series would lose type info in plain Parquet."""
    if series.dtype != "object":
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    return not all(isinstance(v, str) for v in non_null)


def _serialize_dataframe(
    df: pd.DataFrame,
    parquet_path: Path,
    schema_path: Path,
) -> None:
    """Write a DataFrame to Parquet plus a schema sidecar preserving exact types and column names."""
    safe_df = df.copy()
    original_columns = [col for col in safe_df.columns]

    # Parquet requires unique non-empty string column names internally.
    internal_columns: list[str] = []
    seen: dict[str, int] = {}
    for idx, col in enumerate(original_columns):
        name = str(col)
        if name == "":
            name = f"__unnamed_{idx}"
        if name in seen:
            seen[name] += 1
            name = f"{name}__dup_{seen[name]}"
        else:
            seen[name] = 0
        internal_columns.append(name)
    safe_df.columns = internal_columns

    mixed_columns: list[str] = []
    for col_name in safe_df.columns:
        if _needs_typed_encoding(safe_df[col_name]):
            mixed_columns.append(col_name)
            safe_df[col_name] = safe_df[col_name].map(_encode_typed_cell)

    safe_df.to_parquet(parquet_path, engine="pyarrow", index=False)
    schema_meta = {
        "original_columns": [str(c) if not isinstance(c, str) else c for c in original_columns],
        "mixed_columns": mixed_columns,
    }
    schema_path.write_text(json.dumps(schema_meta, indent=2), encoding="utf-8")


def _deserialize_dataframe(parquet_path: Path, schema_path: Path) -> pd.DataFrame:
    """Read a DataFrame from Parquet and restore original column names and mixed-column types."""
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    if schema_path.exists():
        schema_meta = json.loads(schema_path.read_text(encoding="utf-8"))
        for col_name in schema_meta.get("mixed_columns", []):
            if col_name in df.columns:
                df[col_name] = df[col_name].map(_decode_typed_cell).astype(object)
        original_columns = schema_meta.get("original_columns")
        if original_columns and len(original_columns) == len(df.columns):
            df.columns = original_columns
    return df


def save_initial_dataset(
    session_id: str,
    df: pd.DataFrame,
    filename: str,
    sheet_name: str | None = None,
    base_dir: Path | None = None,
) -> None:
    """Persist both original and working Parquet copies plus metadata for a session."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    sdir.mkdir(parents=True, exist_ok=True)

    _serialize_dataframe(df, sdir / "original.parquet", sdir / "original_schema.json")
    _serialize_dataframe(df, sdir / "working.parquet", sdir / "working_schema.json")

    meta = {
        "filename": filename,
        "sheet_name": sheet_name,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }
    (sdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (sdir / "cleaning_log.json").write_text("[]", encoding="utf-8")
    for stale in ("preprocessing_config.json", "ml_last_run.json"):
        stale_path = sdir / stale
        if stale_path.exists():
            stale_path.unlink()


def save_working_dataset(
    session_id: str,
    df: pd.DataFrame,
    base_dir: Path | None = None,
) -> None:
    """Update only the working DataFrame copy without altering the original copy."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    if not (sdir / "original.parquet").exists():
        raise SessionStoreError("No original dataset found for this session.")
    _serialize_dataframe(df, sdir / "working.parquet", sdir / "working_schema.json")


def reset_working_dataset(
    session_id: str,
    base_dir: Path | None = None,
) -> pd.DataFrame:
    """Restore the working DataFrame copy from the original unmodified copy, preserving audit log."""
    df, _ = load_original_dataset(session_id, base_dir=base_dir)
    sdir = _session_dir(session_id, base_dir=base_dir)
    _serialize_dataframe(df, sdir / "working.parquet", sdir / "working_schema.json")
    return df


def load_cleaning_log(
    session_id: str,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Load the persisted cleaning history log for the given session."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    log_path = sdir / "cleaning_log.json"
    if not log_path.exists():
        return []
    return json.loads(log_path.read_text(encoding="utf-8"))


def append_cleaning_log(
    session_id: str,
    entry: dict[str, Any],
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Append a cleaning log entry and persist it for the session."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    log_path = sdir / "cleaning_log.json"
    entries = load_cleaning_log(session_id, base_dir=base_dir)
    entries.append(entry)
    log_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return entries


def save_preprocessing_config(
    session_id: str,
    config_data: dict[str, Any],
    base_dir: Path | None = None,
) -> None:
    """Persist the preprocessing pipeline configuration JSON for a session."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    if not (sdir / "working.parquet").exists():
        raise SessionStoreError("No dataset found for this session. Please upload a file first.")
    (sdir / "preprocessing_config.json").write_text(
        json.dumps(config_data, indent=2),
        encoding="utf-8",
    )


def load_preprocessing_config(
    session_id: str,
    base_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Load the saved preprocessing pipeline configuration for a session, or None."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    cfg_path = sdir / "preprocessing_config.json"
    if not cfg_path.exists():
        return None
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def get_models_dir(session_id: str, base_dir: Path | None = None) -> Path:
    """Return the validated per-session directory for saved ML models."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    mdir = sdir / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    return mdir


def save_last_ml_run(
    session_id: str,
    run_data: dict[str, Any],
    base_dir: Path | None = None,
) -> None:
    """Persist the latest ML training comparison summary for export and reporting."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    (sdir / "ml_last_run.json").write_text(json.dumps(run_data, indent=2), encoding="utf-8")


def load_last_ml_run(
    session_id: str,
    base_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Load the latest ML training comparison summary for a session, or None."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    run_path = sdir / "ml_last_run.json"
    if not run_path.exists():
        return None
    return json.loads(run_path.read_text(encoding="utf-8"))


def save_disease_prediction(
    session_id: str,
    disease: str,
    prediction_data: dict[str, Any],
    base_dir: Path | None = None,
) -> None:
    """Persist the latest prediction for a disease in the user's session without requiring a dataset upload."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    pred_path = sdir / "disease_predictions.json"
    existing: dict[str, Any] = {}
    if pred_path.exists():
        existing = json.loads(pred_path.read_text(encoding="utf-8"))
    existing[disease] = prediction_data
    pred_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def save_pneumonia_images(
    session_id: str,
    original_png_bytes: bytes,
    gradcam_png_bytes: bytes | None = None,
    base_dir: Path | None = None,
) -> None:
    """Persist sanitized Pneumonia original X-ray and optional Grad-CAM PNGs in the session directory."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    orig_path = sdir / "pneumonia_original.png"
    grad_path = sdir / "pneumonia_gradcam.png"

    orig_path.write_bytes(original_png_bytes)
    if gradcam_png_bytes is not None:
        grad_path.write_bytes(gradcam_png_bytes)
    elif grad_path.exists():
        # Remove stale Grad-CAM from an earlier prediction so it is never paired with a new X-ray.
        grad_path.unlink()


def load_pneumonia_images(
    session_id: str | None,
    base_dir: Path | None = None,
) -> tuple[bytes | None, bytes | None]:
    """Load persisted Pneumonia original and Grad-CAM PNG bytes for the session, if present."""
    if not is_valid_session_id(session_id):
        return None, None
    sdir = _session_dir(session_id, base_dir=base_dir)
    orig_path = sdir / "pneumonia_original.png"
    grad_path = sdir / "pneumonia_gradcam.png"
    orig_bytes = orig_path.read_bytes() if orig_path.exists() else None
    grad_bytes = grad_path.read_bytes() if grad_path.exists() else None
    return orig_bytes, grad_bytes


def load_disease_prediction(
    session_id: str | None,
    disease: str,
    base_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Load the latest saved prediction for a disease from the session, or None."""
    if not is_valid_session_id(session_id):
        return None
    sdir = _session_dir(session_id, base_dir=base_dir)
    pred_path = sdir / "disease_predictions.json"
    if not pred_path.exists():
        return None
    data = json.loads(pred_path.read_text(encoding="utf-8"))
    return data.get(disease)


def has_dataset(session_id: str | None, base_dir: Path | None = None) -> bool:
    """Return True if the session has a persisted working dataset."""
    if not is_valid_session_id(session_id):
        return False
    sdir = _session_dir(session_id, base_dir=base_dir)
    return (sdir / "working.parquet").exists() and (sdir / "original.parquet").exists()


def load_working_dataset(
    session_id: str,
    base_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load the working DataFrame and metadata for the given session."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    working_path = sdir / "working.parquet"
    meta_path = sdir / "meta.json"
    if not working_path.exists():
        raise SessionStoreError("No dataset found for this session. Please upload a file first.")

    df = _deserialize_dataframe(working_path, sdir / "working_schema.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return df, meta


def load_original_dataset(
    session_id: str,
    base_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load the original unmodified DataFrame and metadata for the given session."""
    sdir = _session_dir(session_id, base_dir=base_dir)
    original_path = sdir / "original.parquet"
    meta_path = sdir / "meta.json"
    if not original_path.exists():
        raise SessionStoreError("No original dataset found for this session.")

    df = _deserialize_dataframe(original_path, sdir / "original_schema.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return df, meta
