"""API router for Phase 8 Pneumonia chest X-ray prediction."""

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from app.api.data import LAB_SESSION_COOKIE
from app.core.config import get_settings
from app.core.security import get_current_user_api
from app.schemas.pneumonia import PneumoniaPredictResponse
from app.services import pdf_report_service, session_store
from app.services.pneumonia_service import PneumoniaPredictionError, pneumonia_service

router = APIRouter(prefix="/pneumonia", tags=["pneumonia"])


@router.post("/predict", response_model=PneumoniaPredictResponse)
def predict_pneumonia(
    request: Request,
    file: UploadFile = File(...),
    include_gradcam: bool = True,
    _user: str = Depends(get_current_user_api),
):
    """Run lazy-loaded InceptionV3 Pneumonia prediction on an uploaded chest X-ray image."""
    service = getattr(request.app.state, "pneumonia_service", pneumonia_service)
    existing_sid = request.cookies.get(LAB_SESSION_COOKIE)
    session_id = (
        existing_sid
        if session_store.is_valid_session_id(existing_sid)
        else session_store.create_session_id()
    )

    try:
        raw_bytes = file.file.read()
        result = service.predict_image(
            filename=file.filename or "",
            raw_bytes=raw_bytes,
            session_id=session_id,
            include_gradcam=include_gradcam,
        )
    except PneumoniaPredictionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    payload = PneumoniaPredictResponse(**result).model_dump()
    settings = get_settings()
    response = JSONResponse(status_code=200, content=payload)
    response.set_cookie(
        key=LAB_SESSION_COOKIE,
        value=session_id,
        httponly=True,
        samesite="lax",
        secure=settings.is_production,
        path="/",
    )
    return response


@router.get("/report/pdf")
def download_pneumonia_pdf_report(
    request: Request,
    _user: str = Depends(get_current_user_api),
):
    """Download a PDF report for the authenticated session's latest Pneumonia prediction without re-running inference."""
    session_id = request.cookies.get(LAB_SESSION_COOKIE)
    prediction = session_store.load_disease_prediction(session_id, "pneumonia")
    if not prediction:
        raise HTTPException(
            status_code=404,
            detail="No Pneumonia prediction found for this session. Run a prediction first.",
        )

    orig_bytes, grad_bytes = session_store.load_pneumonia_images(session_id)
    pdf_bytes = pdf_report_service.build_disease_pdf_report(
        "pneumonia",
        prediction,
        original_image_bytes=orig_bytes,
        gradcam_image_bytes=grad_bytes,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="pneumonia_prediction_report.pdf"'},
    )
