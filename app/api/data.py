"""Thin API router for dataset upload, Excel sheet inspection, explorer summary, and dashboard."""

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.security import get_current_user_api
from app.schemas.data import DashboardResponse, DatasetSummaryResponse
from app.services import data_service, session_store

LAB_SESSION_COOKIE = "lab_session_id"

router = APIRouter(prefix="/api/data", tags=["data"])


@router.post("/sheets")
async def inspect_excel_sheets(
    file: UploadFile = File(...),
    current_user: str = Depends(get_current_user_api),
):
    """Validate an Excel file and return its sheet names."""
    settings = get_settings()
    content = await file.read()
    try:
        sheets = data_service.list_excel_sheets(
            filename=file.filename or "",
            content=content,
            max_upload_mb=settings.MAX_UPLOAD_MB,
        )
    except data_service.DataValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return {"filename": file.filename, "sheets": sheets}


@router.post("/upload")
async def upload_dataset(
    request: Request,
    file: UploadFile = File(...),
    sheet_name: str | None = Form(None),
    current_user: str = Depends(get_current_user_api),
):
    """Upload a CSV or Excel dataset, persist original/working Parquet, and set session cookie."""
    settings = get_settings()
    content = await file.read()
    filename = file.filename or "dataset"

    try:
        df, selected_sheet, sheets = data_service.validate_and_parse_upload(
            filename=filename,
            content=content,
            max_upload_mb=settings.MAX_UPLOAD_MB,
            sheet_name=sheet_name,
        )
    except data_service.DataValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    existing_sid = request.cookies.get(LAB_SESSION_COOKIE)
    session_id = (
        existing_sid
        if session_store.is_valid_session_id(existing_sid)
        else session_store.create_session_id()
    )

    session_store.save_initial_dataset(
        session_id=session_id,
        df=df,
        filename=filename,
        sheet_name=selected_sheet,
    )

    response = JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "message": "Dataset uploaded successfully.",
            "filename": filename,
            "sheet_name": selected_sheet,
            "sheets": sheets,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        },
    )
    response.set_cookie(
        key=LAB_SESSION_COOKIE,
        value=session_id,
        httponly=True,
        samesite="lax",
        secure=settings.is_production,
        path="/",
    )
    return response


@router.get("/summary", response_model=DatasetSummaryResponse)
async def get_data_summary(
    request: Request,
    n: int = Query(10, ge=1, le=100),
    current_user: str = Depends(get_current_user_api),
):
    """Return the Data Explorer summary for the active session's working DataFrame."""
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

    return data_service.build_explorer_summary(
        df=df,
        filename=meta.get("filename", "dataset"),
        sheet_name=meta.get("sheet_name"),
        n_rows=n,
    )


@router.get("/dashboard", response_model=DashboardResponse)
async def get_dashboard_data(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Return KPIs and Plotly chart JSONs for the active session's working DataFrame."""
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

    return data_service.build_dashboard(
        df=df,
        filename=meta.get("filename", "dataset"),
        sheet_name=meta.get("sheet_name"),
    )
