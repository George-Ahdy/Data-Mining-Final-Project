"""Protected HTML page routes."""

from pathlib import Path
from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.api.data import LAB_SESSION_COOKIE
from app.core.config import get_settings
from app.core.security import get_current_user_page
from app.schemas.preprocessing import PreprocessingConfig
from app.services import cleaning_service, data_service, eda_service, ml_lab_service, session_store

router = APIRouter(tags=["pages"])
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))


@router.get("/", response_class=HTMLResponse)
async def home_page(request: Request, current_user: str = Depends(get_current_user_page)):
    """Render the protected home page with Data Lab and Disease Prediction cards."""
    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={"current_user": current_user, "active_nav": "home"},
    )


@router.get("/lab")
async def data_lab_root(current_user: str = Depends(get_current_user_page)):
    """Redirect /lab to the Data Explorer page."""
    return RedirectResponse(url="/lab/explorer", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/lab/explorer", response_class=HTMLResponse)
async def data_lab_explorer(
    request: Request,
    n: int = Query(10, ge=1, le=100),
    current_user: str = Depends(get_current_user_page),
):
    """Render the Data Lab Explorer page."""
    session_id = request.cookies.get(LAB_SESSION_COOKIE)
    summary = None
    if session_store.has_dataset(session_id):
        df, meta = session_store.load_working_dataset(session_id)
        summary = data_service.build_explorer_summary(
            df=df,
            filename=meta.get("filename", "dataset"),
            sheet_name=meta.get("sheet_name"),
            n_rows=n,
        )

    return templates.TemplateResponse(
        request=request,
        name="lab_explorer.html",
        context={
            "current_user": current_user,
            "active_nav": "lab",
            "active_lab_tab": "explorer",
            "summary": summary,
            "n_rows": n,
        },
    )


@router.get("/lab/dashboard", response_class=HTMLResponse)
async def data_lab_dashboard(
    request: Request,
    current_user: str = Depends(get_current_user_page),
):
    """Render the Data Lab Dashboard page."""
    session_id = request.cookies.get(LAB_SESSION_COOKIE)
    dashboard = None
    if session_store.has_dataset(session_id):
        df, meta = session_store.load_working_dataset(session_id)
        dashboard = data_service.build_dashboard(
            df=df,
            filename=meta.get("filename", "dataset"),
            sheet_name=meta.get("sheet_name"),
        )

    return templates.TemplateResponse(
        request=request,
        name="lab_dashboard.html",
        context={
            "current_user": current_user,
            "active_nav": "lab",
            "active_lab_tab": "dashboard",
            "dashboard": dashboard,
        },
    )


@router.get("/lab/cleaning", response_class=HTMLResponse)
async def data_lab_cleaning(
    request: Request,
    current_user: str = Depends(get_current_user_page),
):
    """Render the Data Lab Cleaning page."""
    session_id = request.cookies.get(LAB_SESSION_COOKIE)
    cleaning_state = None
    if session_store.has_dataset(session_id):
        df, meta = session_store.load_working_dataset(session_id)
        history = session_store.load_cleaning_log(session_id)
        cleaning_state = cleaning_service.build_cleaning_state(
            df=df,
            filename=meta.get("filename", "dataset"),
            history=history,
        )

    return templates.TemplateResponse(
        request=request,
        name="lab_cleaning.html",
        context={
            "current_user": current_user,
            "active_nav": "lab",
            "active_lab_tab": "cleaning",
            "state": cleaning_state,
        },
    )


def _build_lab_column_metadata(df) -> dict:
    """Extract column names, numeric/categorical lists, and filter ranges for EDA & Viz UI."""
    numeric_cols, categorical_cols = data_service.split_column_types(df)
    numeric_bounds = {}
    for col in numeric_cols:
        s = df[col].dropna()
        if not s.empty:
            numeric_bounds[col] = {"min": float(s.min()), "max": float(s.max())}
    categorical_options = {}
    for col in categorical_cols:
        categorical_options[col] = [str(v) for v in df[col].dropna().astype(str).value_counts().head(30).index.tolist()]
    return {
        "columns": [str(c) for c in df.columns],
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "numeric_bounds": numeric_bounds,
        "categorical_options": categorical_options,
    }


@router.get("/lab/eda", response_class=HTMLResponse)
async def data_lab_eda(
    request: Request,
    current_user: str = Depends(get_current_user_page),
):
    """Render the Data Lab EDA page."""
    session_id = request.cookies.get(LAB_SESSION_COOKIE)
    col_meta = None
    desc_stats = None
    filename = None
    if session_store.has_dataset(session_id):
        df, meta = session_store.load_working_dataset(session_id)
        filename = meta.get("filename", "dataset")
        col_meta = _build_lab_column_metadata(df)
        if not df.empty:
            desc_stats = eda_service.compute_descriptive_stats(df)

    return templates.TemplateResponse(
        request=request,
        name="lab_eda.html",
        context={
            "current_user": current_user,
            "active_nav": "lab",
            "active_lab_tab": "eda",
            "filename": filename,
            "col_meta": col_meta,
            "desc_stats": desc_stats,
        },
    )


@router.get("/lab/visualization", response_class=HTMLResponse)
async def data_lab_visualization(
    request: Request,
    current_user: str = Depends(get_current_user_page),
):
    """Render the Data Lab Visualization builder page."""
    session_id = request.cookies.get(LAB_SESSION_COOKIE)
    col_meta = None
    filename = None
    if session_store.has_dataset(session_id):
        df, meta = session_store.load_working_dataset(session_id)
        filename = meta.get("filename", "dataset")
        col_meta = _build_lab_column_metadata(df)

    return templates.TemplateResponse(
        request=request,
        name="lab_visualization.html",
        context={
            "current_user": current_user,
            "active_nav": "lab",
            "active_lab_tab": "visualization",
            "filename": filename,
            "col_meta": col_meta,
        },
    )


@router.get("/lab/preprocessing", response_class=HTMLResponse)
async def data_lab_preprocessing(
    request: Request,
    current_user: str = Depends(get_current_user_page),
):
    """Render the Data Lab Preprocessing pipeline builder page."""
    session_id = request.cookies.get(LAB_SESSION_COOKIE)
    col_meta = None
    saved_config = None
    filename = None
    if session_store.has_dataset(session_id):
        df, meta = session_store.load_working_dataset(session_id)
        filename = meta.get("filename", "dataset")
        col_meta = _build_lab_column_metadata(df)
        raw_cfg = session_store.load_preprocessing_config(session_id)
        if raw_cfg is not None:
            saved_config = raw_cfg
        else:
            saved_config = PreprocessingConfig(random_state=get_settings().RANDOM_STATE).model_dump()

    return templates.TemplateResponse(
        request=request,
        name="lab_preprocessing.html",
        context={
            "current_user": current_user,
            "active_nav": "lab",
            "active_lab_tab": "preprocessing",
            "filename": filename,
            "col_meta": col_meta,
            "saved_config": saved_config,
        },
    )


@router.get("/lab/ml", response_class=HTMLResponse)
async def data_lab_ml(
    request: Request,
    current_user: str = Depends(get_current_user_page),
):
    """Render the Data Lab Machine Learning page."""
    session_id = request.cookies.get(LAB_SESSION_COOKIE)
    col_meta = None
    saved_config = None
    saved_models = []
    filename = None
    if session_store.has_dataset(session_id):
        df, meta = session_store.load_working_dataset(session_id)
        filename = meta.get("filename", "dataset")
        col_meta = _build_lab_column_metadata(df)
        raw_cfg = session_store.load_preprocessing_config(session_id)
        saved_config = (
            raw_cfg
            if raw_cfg is not None
            else PreprocessingConfig(random_state=get_settings().RANDOM_STATE).model_dump()
        )
        saved_models = [m.model_dump() for m in ml_lab_service.list_saved_models(session_id)]

    return templates.TemplateResponse(
        request=request,
        name="lab_ml.html",
        context={
            "current_user": current_user,
            "active_nav": "lab",
            "active_lab_tab": "ml",
            "filename": filename,
            "col_meta": col_meta,
            "saved_config": saved_config,
            "saved_models": saved_models,
            "classification_models": ml_lab_service.CLASSIFICATION_MODELS,
            "regression_models": ml_lab_service.REGRESSION_MODELS,
            "clustering_models": ml_lab_service.CLUSTERING_MODELS,
        },
    )


@router.get("/lab/export", response_class=HTMLResponse)
async def data_lab_export(
    request: Request,
    current_user: str = Depends(get_current_user_page),
):
    """Render the Data Lab Export & Download page."""
    session_id = request.cookies.get(LAB_SESSION_COOKIE)
    col_meta = None
    filename = None
    cleaning_count = 0
    has_prep = False
    saved_models = []
    has_ml_run = False
    if session_store.has_dataset(session_id):
        df, meta = session_store.load_working_dataset(session_id)
        filename = meta.get("filename", "dataset")
        col_meta = _build_lab_column_metadata(df)
        cleaning_count = len(session_store.load_cleaning_log(session_id))
        has_prep = session_store.load_preprocessing_config(session_id) is not None
        saved_models = [m.model_dump() for m in ml_lab_service.list_saved_models(session_id)]
        has_ml_run = session_store.load_last_ml_run(session_id) is not None

    return templates.TemplateResponse(
        request=request,
        name="lab_export.html",
        context={
            "current_user": current_user,
            "active_nav": "lab",
            "active_lab_tab": "export",
            "filename": filename,
            "col_meta": col_meta,
            "cleaning_count": cleaning_count,
            "has_prep": has_prep,
            "saved_models": saved_models,
            "has_ml_run": has_ml_run,
        },
    )


@router.get("/diseases", response_class=HTMLResponse)
async def disease_prediction_placeholder(request: Request, current_user: str = Depends(get_current_user_page)):
    """Protected placeholder route for Disease Prediction (implemented in Phases 7-9)."""
    return templates.TemplateResponse(
        request=request,
        name="coming_soon.html",
        context={
            "current_user": current_user,
            "active_nav": "diseases",
            "section_title": "Disease Prediction",
            "section_description": "Chronic Kidney Disease (CKD), Diabetes, and Pneumonia (Grad-CAM) prediction pages and chatbots will be implemented in Phases 7–9.",
        },
    )
