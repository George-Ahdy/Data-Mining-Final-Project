"""Pydantic v2 schemas for Machine Learning Lab training, comparison, and prediction."""

from typing import Any, Literal
from pydantic import BaseModel, Field

from app.schemas.preprocessing import PreprocessingConfig


class MLTrainRequest(BaseModel):
    """Request to train and compare models using Phase 4 preprocessing."""

    problem_type: Literal["classification", "regression", "clustering"]
    target_column: str | None = None
    feature_columns: list[str] = Field(..., min_length=1)
    models: list[str] = Field(..., min_length=1, max_length=15)
    test_size: float = Field(default=0.2, ge=0.05, le=0.5)
    cv_folds: int = Field(default=5, ge=2, le=10)
    random_state: int = 42
    tuning_method: Literal["none", "grid", "random"] = "none"
    comparison_metric: str | None = None

    # Clustering parameters
    n_clusters: int = Field(default=3, ge=2, le=20)
    dbscan_eps: float = Field(default=0.5, gt=0.0, le=100.0)
    dbscan_min_samples: int = Field(default=5, ge=2, le=100)

    # Phase 4 preprocessing configuration (optional; uses saved or defaults if omitted)
    preprocessing: PreprocessingConfig | None = None


class TrainedModelResult(BaseModel):
    """Evaluation metrics, charts, and saved artifact metadata for one trained model."""

    model_id: str
    model_key: str
    model_name: str
    category: Literal["individual", "ensemble", "clustering"]
    ensemble_family: str | None = None
    metrics: dict[str, Any]
    cv_score_mean: float | None = None
    cv_score_std: float | None = None
    best_params: dict[str, Any] | None = None
    best_cv_score: float | None = None
    confusion_matrix: list[list[int]] | None = None
    class_labels: list[str] | None = None
    roc_curve_data: dict[str, Any] | None = None
    roc_note: str | None = None
    pca_chart: dict[str, Any] | None = None
    feature_importance_chart: dict[str, Any] | None = None
    feature_importance_note: str | None = None
    metric_note: str | None = None


class MLTrainResponse(BaseModel):
    """Full training run summary, comparison table, and ensemble insight."""

    problem_type: str
    target_column: str | None
    feature_columns: list[str]
    comparison_metric: str
    best_model_id: str | None = None
    best_model_name: str | None = None
    ensemble_comparison_text: str
    results: list[TrainedModelResult]
    training_settings: dict[str, Any]


class SavedModelInfo(BaseModel):
    """Metadata for a saved model artifact in the current session."""

    model_id: str
    model_key: str
    model_name: str
    problem_type: str
    target_column: str | None
    feature_columns: list[str]
    feature_types: dict[str, str]
    class_names: list[str] | None = None
    metrics: dict[str, Any]
    created_at: str


class ManualPredictRequest(BaseModel):
    """Request for single-row manual prediction."""

    row: dict[str, Any]


class ManualPredictResponse(BaseModel):
    """Prediction result for a single manually entered row."""

    model_id: str
    model_name: str
    problem_type: str
    prediction: Any
    probabilities: dict[str, float] | None = None


class FilePredictResponse(BaseModel):
    """Prediction results for an uploaded CSV/Excel file."""

    model_id: str
    model_name: str
    problem_type: str
    rows_predicted: int
    predictions: list[dict[str, Any]]
