"""Thin API router for Data Cleaning operations and cleaning history."""

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.data import LAB_SESSION_COOKIE
from app.core.security import get_current_user_api
from app.schemas.cleaning import (
    CategoricalCleanRequest,
    CleaningLogEntry,
    CleaningStateResponse,
    DtypeConversionRequest,
    DuplicateRemoveRequest,
    MissingValueRequest,
    OutlierRequest,
)
from app.services import cleaning_service, session_store

router = APIRouter(prefix="/api/cleaning", tags=["cleaning"])


def _require_session_dataset(request: Request):
    """Load the active session's working DataFrame and metadata, or raise 404."""
    session_id = request.cookies.get(LAB_SESSION_COOKIE)
    if not session_store.has_dataset(session_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No dataset uploaded for this session.",
        )
    try:
        df, meta = session_store.load_working_dataset(session_id)
    except session_store.SessionStoreError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return session_id, df, meta


@router.get("/state", response_model=CleaningStateResponse)
async def get_cleaning_state(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Return current working dataset metadata, duplicate preview, and cleaning history."""
    session_id, df, meta = _require_session_dataset(request)
    history = session_store.load_cleaning_log(session_id)
    return cleaning_service.build_cleaning_state(
        df=df,
        filename=meta.get("filename", "dataset"),
        history=history,
    )


@router.post("/missing", response_model=CleaningLogEntry)
async def apply_missing_values(
    request: Request,
    payload: MissingValueRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Apply a missing-value handling strategy to a column."""
    session_id, df, _ = _require_session_dataset(request)
    try:
        new_df, entry = cleaning_service.handle_missing_values(df, payload)
    except cleaning_service.CleaningValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    session_store.save_working_dataset(session_id, new_df)
    session_store.append_cleaning_log(session_id, entry.model_dump())
    return entry


@router.post("/duplicates", response_model=CleaningLogEntry)
async def apply_remove_duplicates(
    request: Request,
    payload: DuplicateRemoveRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Remove duplicate rows from the working DataFrame."""
    session_id, df, _ = _require_session_dataset(request)
    try:
        new_df, entry = cleaning_service.remove_duplicates(df, payload)
    except cleaning_service.CleaningValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    session_store.save_working_dataset(session_id, new_df)
    session_store.append_cleaning_log(session_id, entry.model_dump())
    return entry


@router.post("/dtype", response_model=CleaningLogEntry)
async def apply_dtype_conversion(
    request: Request,
    payload: DtypeConversionRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Convert a column's data type with explicit error reporting."""
    session_id, df, _ = _require_session_dataset(request)
    try:
        new_df, entry = cleaning_service.convert_column_dtype(df, payload)
    except cleaning_service.CleaningValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    session_store.save_working_dataset(session_id, new_df)
    session_store.append_cleaning_log(session_id, entry.model_dump())
    return entry


@router.post("/outliers", response_model=CleaningLogEntry)
async def apply_outlier_handling(
    request: Request,
    payload: OutlierRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Detect and optionally remove or cap outliers in a numeric column."""
    session_id, df, _ = _require_session_dataset(request)
    try:
        new_df, entry = cleaning_service.handle_outliers(df, payload)
    except cleaning_service.CleaningValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    if payload.action != "report":
        session_store.save_working_dataset(session_id, new_df)
    session_store.append_cleaning_log(session_id, entry.model_dump())
    return entry


@router.post("/categorical", response_model=CleaningLogEntry)
async def apply_categorical_cleaning(
    request: Request,
    payload: CategoricalCleanRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Normalize, map, or merge categories in a single column."""
    session_id, df, _ = _require_session_dataset(request)
    try:
        new_df, entry = cleaning_service.clean_categorical(df, payload)
    except cleaning_service.CleaningValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    session_store.save_working_dataset(session_id, new_df)
    session_store.append_cleaning_log(session_id, entry.model_dump())
    return entry


@router.post("/reset")
async def reset_working_copy(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Restore the working DataFrame from the original dataset and append a reset log entry."""
    session_id, df_before, _ = _require_session_dataset(request)
    restored_df = session_store.reset_working_dataset(session_id)
    entry = cleaning_service.build_reset_log_entry(df_before, restored_df)
    session_store.append_cleaning_log(session_id, entry.model_dump())
    return {
        "message": entry.message,
        "timestamp": entry.timestamp,
        "rows_before": entry.rows_before,
        "rows_after": entry.rows_after,
        "columns_after": int(restored_df.shape[1]),
    }
