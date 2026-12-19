"""Thin API router for interactive Visualization builder and HTML export."""

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from app.api.cleaning import _require_session_dataset
from app.core.config import get_settings
from app.core.security import get_current_user_api
from app.schemas.viz import ChartBuildRequest, ChartBuildResponse, ChartExportHtmlRequest
from app.services import viz_service

router = APIRouter(prefix="/api/viz", tags=["visualization"])


@router.post("/chart", response_model=ChartBuildResponse)
async def post_build_chart(
    request: Request,
    payload: ChartBuildRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Build a Plotly chart JSON from the active working DataFrame."""
    _, df, _ = _require_session_dataset(request)
    settings = get_settings()
    try:
        return viz_service.build_chart(df, payload, random_state=settings.RANDOM_STATE)
    except viz_service.VizValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/export-html")
async def post_export_html(
    payload: ChartExportHtmlRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Export a Plotly figure JSON as a standalone downloadable HTML file."""
    try:
        html = viz_service.export_chart_html(payload.figure, title=payload.title)
    except viz_service.VizValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in payload.title)[:50] or "chart"
    return Response(
        content=html,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.html"'},
    )
