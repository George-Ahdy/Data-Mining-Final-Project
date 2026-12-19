"""Pydantic response schemas for Phase 8 Pneumonia image classification."""

from typing import Any
from pydantic import BaseModel, Field


class PneumoniaPredictResponse(BaseModel):
    """Structured Pneumonia prediction output returned by POST /pneumonia/predict."""

    disease: str = "pneumonia"
    filename: str
    raw_class: str
    label: str
    probability: float = Field(ge=0.0, le=1.0)
    normal_probability: float = Field(ge=0.0, le=1.0)
    pneumonia_probability: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    interpretation: str
    disclaimer: str
    gradcam_available: bool = False
    gradcam_image_base64: str | None = None
    gradcam_note: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
