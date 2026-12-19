"""Thin API router for Diabetes prediction (lazy-loaded model)."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from app.api.data import LAB_SESSION_COOKIE
from app.core.config import get_settings
from app.core.security import get_current_user_api
from app.schemas.disease import DiseasePredictRequest, DiseasePredictResponse
from app.services import model_registry, pdf_report_service, session_store, tabular_predictor

router = APIRouter(tags=["diabetes"])


@router.post("/diabetes/predict", response_model=DiseasePredictResponse)
def predict_diabetes(
    request: Request,
    payload: DiseasePredictRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Validate Diabetes inputs, lazy-load model if needed, run inference, and save to session."""
    registry = getattr(request.app.state, "model_registry", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Model registry is not initialized.")

    try:
        result = tabular_predictor.predict_disease("diabetes", payload.features, registry)
    except tabular_predictor.TabularPredictionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except model_registry.ModelRegistryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    settings = get_settings()
    existing_sid = request.cookies.get(LAB_SESSION_COOKIE)
    session_id = (
        existing_sid
        if session_store.is_valid_session_id(existing_sid)
        else session_store.create_session_id()
    )
    stored_record = {
        **result.model_dump(),
        "predicted_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "input_features": dict(payload.features),
    }
    session_store.save_disease_prediction(session_id, "diabetes", stored_record)

    response = JSONResponse(status_code=200, content=result.model_dump())
    response.set_cookie(
        key=LAB_SESSION_COOKIE,
        value=session_id,
        httponly=True,
        samesite="lax",
        secure=settings.is_production,
        path="/",
    )
    return response


@router.get("/diabetes/report/pdf")
def download_diabetes_pdf_report(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Download a PDF report for the authenticated session's latest Diabetes prediction without re-running inference."""
    session_id = request.cookies.get(LAB_SESSION_COOKIE)
    prediction = session_store.load_disease_prediction(session_id, "diabetes")
    if not prediction:
        raise HTTPException(
            status_code=404,
            detail="No Diabetes prediction found for this session. Run a prediction first.",
        )

    pdf_bytes = pdf_report_service.build_disease_pdf_report("diabetes", prediction)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="diabetes_prediction_report.pdf"'},
    )
