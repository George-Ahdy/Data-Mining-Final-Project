"""Thin API router for Data Lab exports and downloadable analysis reports."""

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from app.api.cleaning import _require_session_dataset
from app.core.security import get_current_user_api
from app.services import ml_lab_service, report_service, session_store

router = APIRouter(prefix="/api/export", tags=["export"])


@router.get("/dataset/csv")
async def export_dataset_csv(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Export the current working (cleaned) dataset as CSV."""
    _, df, meta = _require_session_dataset(request)
    try:
        data = report_service.export_working_dataset_csv(df)
    except report_service.ExportValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    stem = report_service.safe_download_stem(meta.get("filename", "dataset"))
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}_cleaned.csv"'},
    )


@router.get("/dataset/excel")
async def export_dataset_excel(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Export the current working (cleaned) dataset as Excel (.xlsx)."""
    _, df, meta = _require_session_dataset(request)
    try:
        data = report_service.export_working_dataset_excel(df, sheet_name=meta.get("sheet_name"))
    except report_service.ExportValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    stem = report_service.safe_download_stem(meta.get("filename", "dataset"))
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{stem}_cleaned.xlsx"'},
    )


@router.get("/analysis/csv")
async def export_analysis_csv(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Export descriptive analysis summary tables as CSV."""
    _, df, meta = _require_session_dataset(request)
    try:
        data = report_service.export_analysis_results_csv(df)
    except report_service.ExportValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    stem = report_service.safe_download_stem(meta.get("filename", "dataset"))
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}_analysis.csv"'},
    )


@router.get("/analysis/excel")
async def export_analysis_excel(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Export descriptive analysis and correlation matrix as multi-sheet Excel (.xlsx)."""
    _, df, meta = _require_session_dataset(request)
    try:
        data = report_service.export_analysis_results_excel(df)
    except report_service.ExportValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    stem = report_service.safe_download_stem(meta.get("filename", "dataset"))
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{stem}_analysis.xlsx"'},
    )


@router.get("/ml/json")
async def export_ml_json(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Export ML model evaluation and comparison results as JSON."""
    session_id, _, meta = _require_session_dataset(request)
    ml_run = session_store.load_last_ml_run(session_id)
    saved_models = ml_lab_service.list_saved_models(session_id)
    try:
        data = report_service.export_ml_results_json(ml_run, saved_models)
    except report_service.ExportValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    stem = report_service.safe_download_stem(meta.get("filename", "dataset"))
    return Response(
        content=data,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}_ml_results.json"'},
    )


@router.get("/ml/csv")
async def export_ml_csv(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Export ML model evaluation and comparison results as CSV."""
    session_id, _, meta = _require_session_dataset(request)
    ml_run = session_store.load_last_ml_run(session_id)
    saved_models = ml_lab_service.list_saved_models(session_id)
    try:
        data = report_service.export_ml_results_csv(ml_run, saved_models)
    except report_service.ExportValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    stem = report_service.safe_download_stem(meta.get("filename", "dataset"))
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}_ml_results.csv"'},
    )


@router.get("/report/html")
async def export_report_html(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Generate and download a self-contained HTML analysis report for the active session."""
    session_id, df, meta = _require_session_dataset(request)
    cleaning_log = session_store.load_cleaning_log(session_id)
    prep_config = session_store.load_preprocessing_config(session_id)
    ml_run = session_store.load_last_ml_run(session_id)
    saved_models = ml_lab_service.list_saved_models(session_id)

    html_doc = report_service.build_analysis_report_html(
        df=df,
        meta=meta,
        cleaning_log=cleaning_log,
        prep_config=prep_config,
        ml_run=ml_run,
        saved_models=saved_models,
    )
    stem = report_service.safe_download_stem(meta.get("filename", "dataset"))
    return Response(
        content=html_doc,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{stem}_report.html"'},
    )
