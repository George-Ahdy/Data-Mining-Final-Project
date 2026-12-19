"""Leakage-free, reusable Data Preprocessing pipeline builder and preview service."""

from dataclasses import dataclass
import logging
from typing import Any

from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    FunctionTransformer,
    KBinsDiscretizer,
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    StandardScaler,
)

from app.schemas.preprocessing import PreprocessingConfig, PreprocessingPreviewResponse
from app.services.data_service import _records_to_json_safe, split_column_types

logger = logging.getLogger(__name__)


class PreprocessingValidationError(Exception):
    """Raised when preprocessing configuration or data is invalid."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop numeric features whose pairwise Pearson correlation exceeds threshold (fitted on train only)."""

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold
        self.keep_indices_: np.ndarray | None = None
        self.feature_names_in_: np.ndarray | None = None

    def fit(self, X: Any, y: Any = None) -> "CorrelationFilter":
        """Identify columns to keep based on training data correlation matrix."""
        arr = np.asarray(X, dtype=float)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray([str(c) for c in X.columns])
        else:
            self.feature_names_in_ = np.asarray([f"x{i}" for i in range(arr.shape[1])])

        n_cols = arr.shape[1]
        if n_cols <= 1:
            self.keep_indices_ = np.arange(n_cols)
            return self

        df_num = pd.DataFrame(arr)
        corr = df_num.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = {col for col in upper.columns if any(upper[col] > self.threshold)}
        self.keep_indices_ = np.asarray([i for i in range(n_cols) if i not in to_drop], dtype=int)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Select only the retained columns."""
        arr = np.asarray(X)
        if self.keep_indices_ is None or len(self.keep_indices_) == 0:
            return arr[:, :0]
        return arr[:, self.keep_indices_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return retained feature names."""
        names = (
            np.asarray(input_features)
            if input_features is not None
            else (self.feature_names_in_ if self.feature_names_in_ is not None else np.array([]))
        )
        if self.keep_indices_ is None:
            return names
        return names[self.keep_indices_]


@dataclass
class PreparedSplit:
    """Container for train/test splits and fitted preprocessing artifacts."""

    pipeline: ImbPipeline
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray | None
    y_test: np.ndarray | None
    X_train_processed: np.ndarray
    X_test_processed: np.ndarray
    y_train_resampled: np.ndarray | None
    output_feature_names: list[str]
    resolved_problem_type: str | None
    label_encoder: LabelEncoder | None
    notes: list[str]


def _resolve_columns(
    requested: list[str] | None,
    available: list[str],
    all_columns: list[str],
    role: str,
) -> list[str]:
    """Validate and resolve a column subset against available typed columns."""
    if requested is None:
        return list(available)
    for col in requested:
        if col not in all_columns:
            raise PreprocessingValidationError(f"Column '{col}' in {role} does not exist in the dataset.")
        if col not in available:
            raise PreprocessingValidationError(
                f"Column '{col}' is not compatible with {role}."
            )
    return list(requested)


def _resolve_problem_type(y: pd.Series, requested: str) -> str:
    """Determine whether target is classification or regression."""
    if requested in {"classification", "regression"}:
        return requested
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    if y.nunique(dropna=True) <= 15:
        return "classification"
    return "regression"


def _class_counts(y: np.ndarray, label_encoder: LabelEncoder | None) -> dict[str, int]:
    """Count occurrences per class label."""
    values, counts = np.unique(y, return_counts=True)
    if label_encoder is not None:
        labels = label_encoder.inverse_transform(values)
    else:
        labels = values
    return {str(lbl): int(cnt) for lbl, cnt in zip(labels, counts)}


def build_unfitted_pipeline(
    X_train: pd.DataFrame,
    config: PreprocessingConfig,
    resolved_problem_type: str | None = None,
    y_train: np.ndarray | None = None,
    allow_empty: bool = False,
) -> tuple[ImbPipeline, bool]:
    """Build an unfitted imblearn Pipeline from config and training feature schema."""
    all_features = [str(c) for c in X_train.columns]
    numeric_cols, categorical_cols = split_column_types(X_train)

    num_imp_cols = _resolve_columns(config.numeric_impute_columns, numeric_cols, all_features, "numeric imputation")
    cat_imp_cols = _resolve_columns(config.categorical_impute_columns, categorical_cols, all_features, "categorical imputation")
    encode_cols = _resolve_columns(config.encode_columns, categorical_cols, all_features, "encoding")
    scale_cols = _resolve_columns(config.scale_columns, numeric_cols, all_features, "scaling")
    log_cols = _resolve_columns(config.log_transform_columns, numeric_cols, all_features, "log transform")
    bin_cols = _resolve_columns(config.binning_columns, numeric_cols, all_features, "binning")
    poly_cols = _resolve_columns(config.polynomial_columns, numeric_cols, all_features, "polynomial features")
    inter_cols = _resolve_columns(config.interaction_columns, numeric_cols, all_features, "interaction features")

    if len(inter_cols) == 1:
        raise PreprocessingValidationError("Interaction features require at least 2 numeric columns.")

    for col in log_cols:
        train_vals = X_train[col].dropna()
        if not train_vals.empty and (train_vals <= -1).any():
            raise PreprocessingValidationError(
                f"Log transform (log1p) cannot be applied to '{col}': training split contains values <= -1."
            )

    steps: list[tuple[str, Any]] = []

    impute_transformers = []
    if config.numeric_imputer != "none" and num_imp_cols:
        if config.numeric_imputer == "constant":
            if config.numeric_constant is None:
                raise PreprocessingValidationError("numeric_constant is required for constant numeric imputation.")
            imp = SimpleImputer(strategy="constant", fill_value=config.numeric_constant)
        else:
            imp = SimpleImputer(strategy=config.numeric_imputer)
        impute_transformers.append(("num_imp", imp, num_imp_cols))

    if config.categorical_imputer != "none" and cat_imp_cols:
        if config.categorical_imputer == "constant":
            fill_v = config.categorical_constant if config.categorical_constant is not None else "missing"
            c_imp = SimpleImputer(strategy="constant", fill_value=fill_v)
        else:
            c_imp = SimpleImputer(strategy="most_frequent")
        impute_transformers.append(("cat_imp", c_imp, cat_imp_cols))

    if impute_transformers:
        ct_impute = ColumnTransformer(
            transformers=impute_transformers,
            remainder="passthrough",
            verbose_feature_names_out=False,
        )
        ct_impute.set_output(transform="pandas")
        steps.append(("impute", ct_impute))

    eng_transformers = []
    if log_cols:
        eng_transformers.append(
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), log_cols)
        )
    if bin_cols:
        eng_transformers.append(
            (
                "bin",
                KBinsDiscretizer(
                    n_bins=config.binning_n_bins,
                    encode="ordinal",
                    strategy=config.binning_strategy,
                ),
                bin_cols,
            )
        )
    if poly_cols:
        eng_transformers.append(
            (
                "poly",
                PolynomialFeatures(degree=config.polynomial_degree, include_bias=False),
                poly_cols,
            )
        )
    if inter_cols:
        eng_transformers.append(
            (
                "inter",
                PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
                inter_cols,
            )
        )

    if eng_transformers:
        ct_eng = ColumnTransformer(
            transformers=eng_transformers,
            remainder="passthrough",
            verbose_feature_names_out=True,
        )
        ct_eng.set_output(transform="pandas")
        steps.append(("engineer", ct_eng))

    def _stage3_col_name(col: str) -> str:
        return f"remainder__{col}" if eng_transformers else col

    enc_scale_transformers = []
    if config.encoding != "none" and encode_cols:
        mapped_enc_cols = [
            _stage3_col_name(c)
            for c in encode_cols
            if not eng_transformers or c not in (log_cols + bin_cols + poly_cols + inter_cols)
        ]
        if mapped_enc_cols:
            if config.encoding == "onehot":
                enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            else:
                enc = OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                )
            enc_scale_transformers.append(("encode", enc, mapped_enc_cols))

    if config.scaler != "none" and scale_cols:
        mapped_scale_cols = [
            _stage3_col_name(c)
            for c in scale_cols
            if not eng_transformers or c not in (log_cols + bin_cols + poly_cols + inter_cols)
        ]
        if mapped_scale_cols:
            scaler = StandardScaler() if config.scaler == "standard" else MinMaxScaler()
            enc_scale_transformers.append(("scale", scaler, mapped_scale_cols))

    if enc_scale_transformers:
        ct_enc_scale = ColumnTransformer(
            transformers=enc_scale_transformers,
            remainder="passthrough",
            verbose_feature_names_out=False,
        )
        steps.append(("encode_scale", ct_enc_scale))

    if config.feature_selection == "variance_threshold":
        steps.append(("select", VarianceThreshold(threshold=config.variance_threshold)))
    elif config.feature_selection == "correlation_filter":
        steps.append(("select", CorrelationFilter(threshold=config.correlation_threshold)))
    elif config.feature_selection == "select_k_best":
        score_fn = f_classif if resolved_problem_type == "classification" else f_regression
        steps.append(("select", SelectKBest(score_func=score_fn, k=config.select_k)))
    elif config.feature_selection == "model_importance":
        est = (
            RandomForestClassifier(n_estimators=50, random_state=config.random_state)
            if resolved_problem_type == "classification"
            else RandomForestRegressor(n_estimators=50, random_state=config.random_state)
        )
        steps.append(("select", SelectFromModel(est, threshold=config.importance_threshold)))

    has_sampler = False
    if config.imbalance_method in {"smote", "random_oversample", "random_undersample"}:
        if y_train is None:
            raise PreprocessingValidationError("Target values are required for resampling.")
        if config.imbalance_method == "smote":
            _, counts = np.unique(y_train, return_counts=True)
            min_count = int(counts.min())
            if min_count < 2:
                raise PreprocessingValidationError(
                    "SMOTE requires at least 2 samples in every class of the training split."
                )
            k_neighbors = min(5, min_count - 1)
            sampler = SMOTE(random_state=config.random_state, k_neighbors=k_neighbors)
        elif config.imbalance_method == "random_oversample":
            sampler = RandomOverSampler(random_state=config.random_state)
        else:
            sampler = RandomUnderSampler(random_state=config.random_state)
        steps.append(("sampler", sampler))
        has_sampler = True

    if not steps and not allow_empty:
        raise PreprocessingValidationError("At least one preprocessing step must be enabled.")

    return ImbPipeline(steps=steps), has_sampler


def build_and_fit_pipeline(df: pd.DataFrame, config: PreprocessingConfig) -> PreparedSplit:
    """Split data first, build an imblearn/sklearn Pipeline, fit on train only, and transform test."""
    if df.empty or df.shape[0] < 4:
        raise PreprocessingValidationError("Dataset must have at least 4 rows for train/test splitting.")
    if df.shape[1] < 1:
        raise PreprocessingValidationError("Dataset must have at least 1 column.")

    notes: list[str] = []
    work_df = df.copy()
    work_df.columns = [str(c) for c in work_df.columns]

    y_raw: pd.Series | None = None
    resolved_problem_type: str | None = None
    label_encoder: LabelEncoder | None = None

    if config.target_column:
        if config.target_column not in work_df.columns:
            raise PreprocessingValidationError(f"Target column '{config.target_column}' not found.")
        before_drop = len(work_df)
        work_df = work_df.dropna(subset=[config.target_column]).reset_index(drop=True)
        if len(work_df) < 4:
            raise PreprocessingValidationError("Fewer than 4 non-null target rows remain.")
        if len(work_df) < before_drop:
            notes.append(f"Dropped {before_drop - len(work_df)} row(s) with missing target values.")

        y_raw = work_df[config.target_column]
        X = work_df.drop(columns=[config.target_column])
        if X.shape[1] < 1:
            raise PreprocessingValidationError("At least 1 feature column is required besides the target.")

        resolved_problem_type = _resolve_problem_type(y_raw, config.problem_type)
        if resolved_problem_type == "regression" and not (
            pd.api.types.is_numeric_dtype(y_raw) and not pd.api.types.is_bool_dtype(y_raw)
        ):
            raise PreprocessingValidationError(
                f"Regression requires a numeric target column; '{config.target_column}' has dtype '{y_raw.dtype}'."
            )
        if resolved_problem_type == "classification" and y_raw.nunique() < 2:
            raise PreprocessingValidationError("Classification target must have at least 2 distinct classes.")
    else:
        X = work_df
        if config.feature_selection in {"select_k_best", "model_importance"}:
            raise PreprocessingValidationError(
                f"Feature selection '{config.feature_selection}' requires selecting a target column."
            )
        if config.imbalance_method != "none":
            raise PreprocessingValidationError("Imbalance handling requires selecting a classification target column.")

    if config.imbalance_method != "none" and resolved_problem_type != "classification":
        raise PreprocessingValidationError(
            "Imbalanced data handling is only available for classification targets."
        )

    # 1. TRAIN / TEST SPLIT FIRST (zero leakage)
    if y_raw is not None:
        stratify_arg = None
        if resolved_problem_type == "classification":
            vc = y_raw.value_counts()
            if (vc >= 2).all():
                stratify_arg = y_raw
            else:
                notes.append("Stratified split skipped because at least one class has fewer than 2 samples.")
        X_train, X_test, y_train_raw, y_test_raw = train_test_split(
            X,
            y_raw,
            test_size=config.test_size,
            random_state=config.random_state,
            stratify=stratify_arg,
        )
        if resolved_problem_type == "classification":
            label_encoder = LabelEncoder()
            y_train = label_encoder.fit_transform(y_train_raw.astype(str))
            known_classes = set(label_encoder.classes_)
            if not set(y_test_raw.astype(str)).issubset(known_classes):
                raise PreprocessingValidationError(
                    "Test split contains target classes not present in training split. Increase dataset size or adjust test_size."
                )
            y_test = label_encoder.transform(y_test_raw.astype(str))
        else:
            y_train = y_train_raw.to_numpy(dtype=float)
            y_test = y_test_raw.to_numpy(dtype=float)
    else:
        X_train, X_test = train_test_split(
            X,
            test_size=config.test_size,
            random_state=config.random_state,
        )
        y_train = None
        y_test = None

    pipeline, has_sampler = build_unfitted_pipeline(
        X_train=X_train,
        config=config,
        resolved_problem_type=resolved_problem_type,
        y_train=y_train,
    )
    if config.imbalance_method == "class_weight":
        notes.append("Class weights ('balanced') recorded in config for Phase 5 model training.")

    try:
        if has_sampler:
            X_train_out, y_train_res = pipeline.fit_resample(X_train, y_train)
            X_test_out = pipeline[:-1].transform(X_test)
        else:
            X_train_out = pipeline.fit_transform(X_train, y_train)
            y_train_res = y_train
            X_test_out = pipeline.transform(X_test)
    except PreprocessingValidationError:
        raise
    except Exception as exc:
        logger.exception("Preprocessing pipeline fit/transform failed")
        raise PreprocessingValidationError(
            f"Preprocessing failed: {exc}. Ensure categorical columns are encoded and missing values are imputed before scaling, selection, or resampling."
        ) from exc

    X_train_arr = np.asarray(X_train_out)
    X_test_arr = np.asarray(X_test_out)

    try:
        feat_pipeline = pipeline[:-1] if has_sampler else pipeline
        out_names = [str(n) for n in feat_pipeline.get_feature_names_out()]
    except Exception:
        out_names = [f"f_{i}" for i in range(X_train_arr.shape[1])]

    return PreparedSplit(
        pipeline=pipeline,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_processed=X_train_arr,
        X_test_processed=X_test_arr,
        y_train_resampled=y_train_res,
        output_feature_names=out_names,
        resolved_problem_type=resolved_problem_type,
        label_encoder=label_encoder,
        notes=notes,
    )


def preview_preprocessing(df: pd.DataFrame, config: PreprocessingConfig) -> PreprocessingPreviewResponse:
    """Fit preprocessing on train split, transform test split, and return preview + class distributions."""
    prepared = build_and_fit_pipeline(df, config)

    preview_df = pd.DataFrame(
        prepared.X_train_processed[:15],
        columns=prepared.output_feature_names,
    )
    class_before = None
    class_after = None
    test_dist = None
    if prepared.resolved_problem_type == "classification" and prepared.y_train is not None:
        class_before = _class_counts(prepared.y_train, prepared.label_encoder)
        if prepared.y_train_resampled is not None:
            class_after = _class_counts(prepared.y_train_resampled, prepared.label_encoder)
        if prepared.y_test is not None:
            test_dist = _class_counts(prepared.y_test, prepared.label_encoder)

    return PreprocessingPreviewResponse(
        config=config,
        resolved_problem_type=prepared.resolved_problem_type,
        train_rows_before_resample=int(len(prepared.X_train)),
        train_rows_after_resample=int(len(prepared.X_train_processed)),
        test_rows=int(len(prepared.X_test_processed)),
        input_feature_count=int(prepared.X_train.shape[1]),
        output_feature_count=int(prepared.X_train_processed.shape[1]),
        output_feature_names=prepared.output_feature_names,
        preview_rows=_records_to_json_safe(preview_df),
        class_distribution_before=class_before,
        class_distribution_after=class_after,
        test_class_distribution=test_dist,
        notes=prepared.notes,
    )
