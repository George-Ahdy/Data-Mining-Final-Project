"""Thin API router for Exploratory Data Analysis (EDA)."""

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.cleaning import _require_session_dataset
from app.core.security import get_current_user_api
from app.schemas.eda import (
    BivariateRequest,
    BivariateResponse,
    CorrelationRequest,
    CorrelationResponse,
    DescriptiveStatsResponse,
    FrequencyRequest,
    FrequencyResponse,
    GroupByRequest,
    GroupByResponse,
    MultivariateRequest,
    MultivariateResponse,
    UnivariateRequest,
    UnivariateResponse,
)
from app.services import eda_service

router = APIRouter(prefix="/api/eda", tags=["eda"])


@router.get("/descriptive", response_model=DescriptiveStatsResponse)
async def get_descriptive_stats(
    request: Request,
    current_user: str = Depends(get_current_user_api),
):
    """Compute descriptive statistics for numeric and categorical columns."""
    _, df, _ = _require_session_dataset(request)
    try:
        return eda_service.compute_descriptive_stats(df)
    except eda_service.EdaValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/frequency", response_model=FrequencyResponse)
async def post_frequency(
    request: Request,
    payload: FrequencyRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Compute frequency distribution for a selected column."""
    _, df, _ = _require_session_dataset(request)
    try:
        return eda_service.compute_frequency_distribution(df, payload.column, payload.top_n)
    except eda_service.EdaValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/groupby", response_model=GroupByResponse)
async def post_groupby(
    request: Request,
    payload: GroupByRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Perform group-by aggregation on the working dataset."""
    _, df, _ = _require_session_dataset(request)
    try:
        return eda_service.compute_groupby(df, payload)
    except eda_service.EdaValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/correlation", response_model=CorrelationResponse)
async def post_correlation(
    request: Request,
    payload: CorrelationRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Compute Pearson or Spearman correlation matrix."""
    _, df, _ = _require_session_dataset(request)
    try:
        return eda_service.compute_correlation(df, payload.method)
    except eda_service.EdaValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/univariate", response_model=UnivariateResponse)
async def post_univariate(
    request: Request,
    payload: UnivariateRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Run univariate analysis for a column."""
    _, df, _ = _require_session_dataset(request)
    try:
        return eda_service.compute_univariate(df, payload.column)
    except eda_service.EdaValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/bivariate", response_model=BivariateResponse)
async def post_bivariate(
    request: Request,
    payload: BivariateRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Run bivariate analysis for two columns."""
    _, df, _ = _require_session_dataset(request)
    try:
        return eda_service.compute_bivariate(df, payload)
    except eda_service.EdaValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/multivariate", response_model=MultivariateResponse)
async def post_multivariate(
    request: Request,
    payload: MultivariateRequest,
    current_user: str = Depends(get_current_user_api),
):
    """Run multivariate analysis across 2-6 columns."""
    _, df, _ = _require_session_dataset(request)
    try:
        return eda_service.compute_multivariate(df, payload)
    except eda_service.EdaValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
