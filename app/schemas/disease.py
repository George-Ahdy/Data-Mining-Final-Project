"""Pydantic v2 schemas for Phase 7 Disease Prediction (CKD & Diabetes)."""

from typing import Any
from pydantic import BaseModel, Field


class DiseasePredictRequest(BaseModel):
    """Input feature map for a tabular disease prediction request."""

    features: dict[str, Any] = Field(..., min_length=1)


class DiseasePredictResponse(BaseModel):
    """Standardized disease prediction response."""

    disease: str
    raw_class: str
    label: str
    probability: float
    probabilities: dict[str, float]
    interpretation: str
    disclaimer: str
    details: dict[str, Any] = Field(default_factory=dict)
