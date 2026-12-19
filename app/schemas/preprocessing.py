"""Pydantic v2 schemas for configurable, leakage-free Data Preprocessing pipelines."""

from typing import Any, Literal
from pydantic import BaseModel, Field


class PreprocessingConfig(BaseModel):
    """Serializable preprocessing pipeline configuration."""

    target_column: str | None = None
    problem_type: Literal["auto", "classification", "regression"] = "auto"
    test_size: float = Field(default=0.2, ge=0.05, le=0.5)
    random_state: int = 42

    # Missing value imputation
    numeric_imputer: Literal["none", "mean", "median", "constant"] = "median"
    numeric_constant: float | None = None
    numeric_impute_columns: list[str] | None = None

    categorical_imputer: Literal["none", "most_frequent", "constant"] = "most_frequent"
    categorical_constant: str | None = None
    categorical_impute_columns: list[str] | None = None

    # Encoding
    encoding: Literal["none", "onehot", "label"] = "onehot"
    encode_columns: list[str] | None = None

    # Scaling
    scaler: Literal["none", "standard", "minmax"] = "standard"
    scale_columns: list[str] | None = None

    # Feature engineering
    log_transform_columns: list[str] = Field(default_factory=list)
    binning_columns: list[str] = Field(default_factory=list)
    binning_n_bins: int = Field(default=4, ge=2, le=20)
    binning_strategy: Literal["quantile", "uniform", "kmeans"] = "quantile"
    polynomial_columns: list[str] = Field(default_factory=list)
    polynomial_degree: int = Field(default=2, ge=2, le=3)
    interaction_columns: list[str] = Field(default_factory=list)

    # Feature selection
    feature_selection: Literal[
        "none",
        "variance_threshold",
        "correlation_filter",
        "select_k_best",
        "model_importance",
    ] = "none"
    variance_threshold: float = Field(default=0.0, ge=0.0)
    correlation_threshold: float = Field(default=0.95, gt=0.0, le=1.0)
    select_k: int = Field(default=5, ge=1, le=500)
    importance_threshold: str = "median"

    # Imbalanced data handling (classification only)
    imbalance_method: Literal[
        "none",
        "class_weight",
        "smote",
        "random_oversample",
        "random_undersample",
    ] = "none"


class PreprocessingPreviewResponse(BaseModel):
    """Result of fitting the preprocessing pipeline on training split and transforming test split."""

    config: PreprocessingConfig
    resolved_problem_type: str | None = None
    train_rows_before_resample: int
    train_rows_after_resample: int
    test_rows: int
    input_feature_count: int
    output_feature_count: int
    output_feature_names: list[str]
    preview_rows: list[dict[str, Any]]
    class_distribution_before: dict[str, int] | None = None
    class_distribution_after: dict[str, int] | None = None
    test_class_distribution: dict[str, int] | None = None
    notes: list[str] = Field(default_factory=list)


class PreprocessingSaveResponse(BaseModel):
    """Confirmation of saved preprocessing configuration."""

    message: str
    config: PreprocessingConfig
