"""Thin API router for Machine Learning Lab training, model downloads, and predictions."""

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from app.api.cleaning import _require_session_dataset
from app.core.config import get_settings
from app.core.security import get_current_user_api
from app.schemas.ml_lab import (
    FilePredictResponse,
    ManualPredictRequest,
    ManualPredictResponse,
    MLTrainRequest,
    MLTrainResponse,
    SavedModelInfo,
)
from app.services import data_service, ml_lab_service, session_store

router = APIRouter(prefix="/api/ml", tags=["ml_lab"])


@router.post("/train", response_model=MLTrainResponse)
async def post_train_models(
    request: Request,
    payload: MLTrainRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Train and compare selected models using Phase 4 preprocessing inside CV."""
    session_id, df, _ = _require_session_dataset(request)
    saved_prep = session_store.load_preprocessing_config(session_id)
    try:
        return ml_lab_service.train_and_evaluate(
            df=df,
            req=payload,
            session_id=session_id,
            saved_prep_config=saved_prep,
        )
    except ml_lab_service.MLLabValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.get("/models", response_model=list[SavedModelInfo])
async def get_saved_models(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """List trained models saved in the active session."""
    session_id, _, _ = _require_session_dataset(request)
    return ml_lab_service.list_saved_models(session_id)


@router.get("/models/{model_id}/download")
async def download_saved_model(
    request: Request,
    model_id: str,
    current_user: str = Depends(get_current_user_api),
):
    """Download a trained joblib pipeline artifact from the active session."""
    session_id, _, _ = _require_session_dataset(request)
    try:
        _, model_path = ml_lab_service.load_saved_model(session_id, model_id)
    except ml_lab_service.MLLabValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return FileResponse(
        path=str(model_path),
        media_type="application/octet-stream",
        filename=f"model_{model_id}.joblib",
    )


@router.post("/models/{model_id}/predict-manual", response_model=ManualPredictResponse)
async def post_predict_manual(
    request: Request,
    model_id: str,
    payload: ManualPredictRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Run inference on a single manually entered row without refitting preprocessing."""
    session_id, _, _ = _require_session_dataset(request)
    try:
        return ml_lab_service.predict_manual_row(session_id, model_id, payload.row)
    except ml_lab_service.MLLabValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/models/{model_id}/predict-file", response_model=FilePredictResponse)
async def post_predict_file(
    request: Request,
    model_id: str,
    file: UploadFile = File(...),
    current_user: str = Depends(get_current_user_api),
):
    """Validate an uploaded CSV/Excel file and run batch inference without refitting."""
    session_id, _, _ = _require_session_dataset(request)
    settings = get_settings()
    content = await file.read()
    try:
        df, _, _ = data_service.validate_and_parse_upload(
            filename=file.filename or "predict.csv",
            content=content,
            max_upload_mb=settings.MAX_UPLOAD_MB,
        )
        return ml_lab_service.predict_from_dataframe(session_id, model_id, df)
    except data_service.DataValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except ml_lab_service.MLLabValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
