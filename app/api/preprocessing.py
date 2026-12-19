"""Thin API router for configurable, leakage-free Data Preprocessing."""

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.cleaning import _require_session_dataset
from app.core.config import get_settings
from app.core.security import get_current_user_api
from app.schemas.preprocessing import (
    PreprocessingConfig,
    PreprocessingPreviewResponse,
    PreprocessingSaveResponse,
)
from app.services import preprocessing_service, session_store

router = APIRouter(prefix="/api/preprocessing", tags=["preprocessing"])


@router.get("/config", response_model=PreprocessingConfig)
async def get_saved_preprocessing_config(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Return the saved preprocessing pipeline configuration for the active session."""
    session_id, _, _ = _require_session_dataset(request)
    saved = session_store.load_preprocessing_config(session_id)
    if saved is not None:
        return PreprocessingConfig(**saved)
    settings = get_settings()
    return PreprocessingConfig(random_state=settings.RANDOM_STATE)


@router.post("/preview", response_model=PreprocessingPreviewResponse)
async def post_preview_preprocessing(
    request: Request,
    payload: PreprocessingConfig,
    current_user: str = Depends(get_current_user_api),
):
    """Split train/test first, fit pipeline on train only, and return processed training preview."""
    _, df, _ = _require_session_dataset(request)
    try:
        return preprocessing_service.preview_preprocessing(df, payload)
    except preprocessing_service.PreprocessingValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/save", response_model=PreprocessingSaveResponse)
async def post_save_preprocessing(
    request: Request,
    payload: PreprocessingConfig,
    current_user: str = Depends(get_current_user_api),
):
    """Validate and persist the preprocessing pipeline configuration for the active session."""
    session_id, df, _ = _require_session_dataset(request)
    try:
        preprocessing_service.build_and_fit_pipeline(df, payload)
    except preprocessing_service.PreprocessingValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    session_store.save_preprocessing_config(session_id, payload.model_dump())
    return PreprocessingSaveResponse(
        message="Preprocessing pipeline configuration saved for this session.",
        config=payload,
    )
