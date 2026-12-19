"""Machine Learning Lab service: training, CV, tuning, evaluation, feature importance, and prediction."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any
import uuid

from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.schemas.ml_lab import (
    FilePredictResponse,
    ManualPredictResponse,
    MLTrainRequest,
    MLTrainResponse,
    SavedModelInfo,
    TrainedModelResult,
)
from app.schemas.preprocessing import PreprocessingConfig
from app.services import preprocessing_service, session_store
from app.services.data_service import _to_json_safe, split_column_types

logger = logging.getLogger(__name__)

_SAFE_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")

CLASSIFICATION_MODELS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"name": "Logistic Regression", "category": "individual", "family": None},
    "decision_tree": {"name": "Decision Tree", "category": "individual", "family": None},
    "knn": {"name": "K-Nearest Neighbors (KNN)", "category": "individual", "family": None},
    "svm": {"name": "Support Vector Machine (SVM)", "category": "individual", "family": None},
    "naive_bayes": {"name": "Naive Bayes", "category": "individual", "family": None},
    "random_forest": {"name": "Random Forest", "category": "ensemble", "family": "Bagging"},
    "bagging": {"name": "Bagging Classifier", "category": "ensemble", "family": "Bagging"},
    "adaboost": {"name": "AdaBoost Classifier", "category": "ensemble", "family": "Boosting"},
    "gradient_boosting": {"name": "Gradient Boosting Classifier", "category": "ensemble", "family": "Boosting"},
    "stacking": {"name": "Stacking Classifier", "category": "ensemble", "family": "Stacking"},
}

REGRESSION_MODELS: dict[str, dict[str, Any]] = {
    "linear_regression": {"name": "Linear Regression", "category": "individual", "family": None},
    "polynomial_regression": {"name": "Polynomial Regression (deg 2)", "category": "individual", "family": None},
    "decision_tree_regressor": {"name": "Decision Tree Regressor", "category": "individual", "family": None},
    "random_forest_regressor": {"name": "Random Forest Regressor", "category": "ensemble", "family": "Bagging"},
    "bagging_regressor": {"name": "Bagging Regressor", "category": "ensemble", "family": "Bagging"},
    "adaboost_regressor": {"name": "AdaBoost Regressor", "category": "ensemble", "family": "Boosting"},
    "gradient_boosting_regressor": {"name": "Gradient Boosting Regressor", "category": "ensemble", "family": "Boosting"},
    "stacking_regressor": {"name": "Stacking Regressor", "category": "ensemble", "family": "Stacking"},
}

CLUSTERING_MODELS: dict[str, dict[str, Any]] = {
    "kmeans": {"name": "K-Means", "category": "clustering", "family": None},
    "dbscan": {"name": "DBSCAN", "category": "clustering", "family": None},
    "hierarchical": {"name": "Hierarchical (Agglomerative)", "category": "clustering", "family": None},
}

LOWER_IS_BETTER_METRICS = {"mae", "mse", "rmse", "davies_bouldin"}


class MLLabValidationError(Exception):
    """Raised when ML training or prediction inputs are invalid."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _validate_model_id(model_id: str) -> None:
    if not _SAFE_MODEL_ID_RE.match(model_id):
        raise MLLabValidationError("Invalid model identifier.", status_code=400)


def _create_estimator(
    problem_type: str,
    model_key: str,
    req: MLTrainRequest,
    use_class_weight: bool,
    n_train_rows: int,
) -> tuple[Any, dict[str, list[Any]]]:
    """Instantiate an sklearn estimator and its small default hyperparameter tuning grid."""
    rs = req.random_state
    cw = "balanced" if use_class_weight else None

    if problem_type == "classification":
        if model_key == "logistic_regression":
            return (
                LogisticRegression(max_iter=1000, class_weight=cw, random_state=rs),
                {"estimator__C": [0.1, 1.0, 10.0]},
            )
        if model_key == "decision_tree":
            return (
                DecisionTreeClassifier(class_weight=cw, random_state=rs),
                {"estimator__max_depth": [None, 5, 10], "estimator__min_samples_split": [2, 5]},
            )
        if model_key == "knn":
            k_default = min(5, max(1, n_train_rows - 1))
            k_opts = sorted({k for k in [3, 5, 7] if k < n_train_rows}) or [1]
            return (
                KNeighborsClassifier(n_neighbors=k_default),
                {"estimator__n_neighbors": k_opts},
            )
        if model_key == "svm":
            return (
                SVC(probability=True, class_weight=cw, random_state=rs),
                {"estimator__C": [0.5, 1.0, 5.0], "estimator__kernel": ["rbf", "linear"]},
            )
        if model_key == "naive_bayes":
            return (
                GaussianNB(),
                {"estimator__var_smoothing": [1e-9, 1e-7]},
            )
        if model_key == "random_forest":
            return (
                RandomForestClassifier(n_estimators=100, class_weight=cw, random_state=rs),
                {"estimator__n_estimators": [50, 100], "estimator__max_depth": [None, 8]},
            )
        if model_key == "bagging":
            return (
                BaggingClassifier(n_estimators=30, random_state=rs),
                {"estimator__n_estimators": [15, 30]},
            )
        if model_key == "adaboost":
            return (
                AdaBoostClassifier(n_estimators=50, random_state=rs),
                {"estimator__n_estimators": [30, 50], "estimator__learning_rate": [0.5, 1.0]},
            )
        if model_key == "gradient_boosting":
            return (
                GradientBoostingClassifier(n_estimators=100, random_state=rs),
                {"estimator__n_estimators": [50, 100], "estimator__learning_rate": [0.05, 0.1]},
            )
        if model_key == "stacking":
            estimators = [
                ("lr", LogisticRegression(max_iter=1000, class_weight=cw, random_state=rs)),
                ("dt", DecisionTreeClassifier(max_depth=5, class_weight=cw, random_state=rs)),
                ("rf", RandomForestClassifier(n_estimators=50, class_weight=cw, random_state=rs)),
            ]
            return (
                StackingClassifier(
                    estimators=estimators,
                    final_estimator=LogisticRegression(max_iter=1000, random_state=rs),
                    cv=min(3, max(2, req.cv_folds)),
                ),
                {"estimator__final_estimator__C": [0.5, 1.0]},
            )

    if problem_type == "regression":
        if model_key == "linear_regression":
            return LinearRegression(), {}
        if model_key == "polynomial_regression":
            return (
                SkPipeline([
                    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                    ("linreg", LinearRegression()),
                ]),
                {"estimator__poly__degree": [2, 3]},
            )
        if model_key == "decision_tree_regressor":
            return (
                DecisionTreeRegressor(random_state=rs),
                {"estimator__max_depth": [None, 5, 10]},
            )
        if model_key == "random_forest_regressor":
            return (
                RandomForestRegressor(n_estimators=100, random_state=rs),
                {"estimator__n_estimators": [50, 100], "estimator__max_depth": [None, 8]},
            )
        if model_key == "bagging_regressor":
            return (
                BaggingRegressor(n_estimators=30, random_state=rs),
                {"estimator__n_estimators": [15, 30]},
            )
        if model_key == "adaboost_regressor":
            return (
                AdaBoostRegressor(n_estimators=50, random_state=rs),
                {"estimator__n_estimators": [30, 50], "estimator__learning_rate": [0.5, 1.0]},
            )
        if model_key == "gradient_boosting_regressor":
            return (
                GradientBoostingRegressor(n_estimators=100, random_state=rs),
                {"estimator__n_estimators": [50, 100], "estimator__learning_rate": [0.05, 0.1]},
            )
        if model_key == "stacking_regressor":
            estimators = [
                ("lr", LinearRegression()),
                ("dt", DecisionTreeRegressor(max_depth=5, random_state=rs)),
                ("rf", RandomForestRegressor(n_estimators=50, random_state=rs)),
            ]
            return (
                StackingRegressor(estimators=estimators, final_estimator=LinearRegression()),
                {},
            )

    if problem_type == "clustering":
        if model_key == "kmeans":
            return KMeans(n_clusters=req.n_clusters, random_state=rs, n_init="auto"), {}
        if model_key == "dbscan":
            return DBSCAN(eps=req.dbscan_eps, min_samples=req.dbscan_min_samples), {}
        if model_key == "hierarchical":
            return AgglomerativeClustering(n_clusters=req.n_clusters), {}

    raise MLLabValidationError(f"Unsupported model '{model_key}' for {problem_type}.")


def _extract_feature_importance(
    fitted_pipeline: ImbPipeline,
    model_name: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Extract feature_importances_ or coefficients from the fitted estimator and build a Plotly chart."""
    estimator = fitted_pipeline.named_steps["estimator"]
    pre_pipeline = fitted_pipeline[:-1]
    try:
        feature_names = [str(n) for n in pre_pipeline.get_feature_names_out()]
    except Exception:
        feature_names = []

    importances: np.ndarray | None = None
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if importances is None or len(importances) == 0:
        return None, f"Feature importance is not natively exposed by {model_name}."

    if len(feature_names) != len(importances):
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    pairs = sorted(zip(feature_names, importances.tolist()), key=lambda x: x[1], reverse=True)[:20]
    pairs_rev = list(reversed(pairs))
    fig = go.Figure(
        data=[
            go.Bar(
                x=[round(float(v), 5) for _, v in pairs_rev],
                y=[k for k, _ in pairs_rev],
                orientation="h",
                marker_color="#0d6efd",
            )
        ]
    )
    fig.update_layout(
        title=f"Feature Importance — {model_name}",
        xaxis_title="Importance / |Coefficient|",
        yaxis_title="Feature",
        margin={"l": 140, "r": 20, "t": 50, "b": 40},
        template="plotly_white",
    )
    return json.loads(fig.to_json()), None


def _build_pca_cluster_chart(X_proc: np.ndarray, labels: np.ndarray, model_name: str) -> dict[str, Any]:
    """Build a 2D PCA scatter plot colored by cluster assignment."""
    if X_proc.shape[1] >= 2:
        coords = PCA(n_components=2, random_state=42).fit_transform(X_proc)
        x_vals, y_vals = coords[:, 0].tolist(), coords[:, 1].tolist()
        x_title, y_title = "PCA 1", "PCA 2"
    else:
        x_vals = X_proc[:, 0].tolist()
        y_vals = [0.0] * len(x_vals)
        x_title, y_title = "Feature 1", "Constant 0"

    fig = go.Figure()
    for lbl in sorted(set(labels.tolist())):
        mask = labels == lbl
        name = "Noise (-1)" if lbl == -1 else f"Cluster {lbl}"
        fig.add_trace(
            go.Scatter(
                x=[x_vals[i] for i, m in enumerate(mask) if m],
                y=[y_vals[i] for i, m in enumerate(mask) if m],
                mode="markers",
                name=name,
            )
        )
    fig.update_layout(
        title=f"2D PCA Cluster Plot — {model_name}",
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_white",
    )
    return json.loads(fig.to_json())


def _is_better(new_val: float, best_val: float, metric: str) -> bool:
    if metric in LOWER_IS_BETTER_METRICS:
        return new_val < best_val
    return new_val > best_val


def _generate_ensemble_comparison_text(
    results: list[TrainedModelResult],
    metric: str,
) -> str:
    """Answer whether ensemble models improved over the best individual model."""
    ind_scores = [
        (r.model_name, r.metrics.get(metric))
        for r in results
        if r.category == "individual" and r.metrics.get(metric) is not None
    ]
    ens_scores = [
        (r.model_name, r.metrics.get(metric))
        for r in results
        if r.category == "ensemble" and r.metrics.get(metric) is not None
    ]
    if not ind_scores and not ens_scores:
        return "No comparable supervised metrics were produced."
    if not ens_scores:
        return "No ensemble models were trained in this run; train at least one ensemble model to compare against individual models."
    if not ind_scores:
        return "No individual models were trained in this run; train at least one individual model to compare against ensemble models."

    best_ind_name, best_ind_val = (
        min(ind_scores, key=lambda x: x[1]) if metric in LOWER_IS_BETTER_METRICS else max(ind_scores, key=lambda x: x[1])
    )
    best_ens_name, best_ens_val = (
        min(ens_scores, key=lambda x: x[1]) if metric in LOWER_IS_BETTER_METRICS else max(ens_scores, key=lambda x: x[1])
    )

    if _is_better(best_ens_val, best_ind_val, metric):
        return (
            f"Yes — ensemble models improved results over the best individual model on {metric}: "
            f"{best_ens_name} ({best_ens_val}) outperformed {best_ind_name} ({best_ind_val})."
        )
    if best_ens_val == best_ind_val:
        return (
            f"No — the best ensemble ({best_ens_name}: {best_ens_val}) tied with the best individual model "
            f"({best_ind_name}: {best_ind_val}) on {metric}."
        )
    return (
        f"No — ensemble models did not improve over the best individual model on {metric}: "
        f"{best_ind_name} ({best_ind_val}) outperformed {best_ens_name} ({best_ens_val})."
    )


def _save_model_artifact(
    models_dir: Path,
    model_id: str,
    artifact: dict[str, Any],
    info: SavedModelInfo,
) -> None:
    joblib.dump(artifact, models_dir / f"{model_id}.joblib")
    (models_dir / f"{model_id}.json").write_text(info.model_dump_json(indent=2), encoding="utf-8")


def train_and_evaluate(
    df: pd.DataFrame,
    req: MLTrainRequest,
    session_id: str,
    saved_prep_config: dict[str, Any] | None = None,
    base_dir: Path | None = None,
) -> MLTrainResponse:
    """Train selected models using Phase 4 preprocessing inside CV, evaluate, compare, and save artifacts."""
    if df.empty or len(df) < 6:
        raise MLLabValidationError("Dataset must have at least 6 rows for ML training.")

    work_df = df.copy()
    work_df.columns = [str(c) for c in work_df.columns]

    for col in req.feature_columns:
        if col not in work_df.columns:
            raise MLLabValidationError(f"Feature column '{col}' does not exist in the dataset.")

    # Resolve preprocessing config (reuse Phase 4 saved config or default, without overwriting saved config)
    if req.preprocessing is not None:
        prep_cfg = req.preprocessing.model_copy()
    elif saved_prep_config is not None:
        prep_cfg = PreprocessingConfig(**saved_prep_config)
    else:
        prep_cfg = PreprocessingConfig(random_state=req.random_state)

    prep_cfg.test_size = req.test_size
    prep_cfg.random_state = req.random_state

    # Filter any column-specific lists in prep_cfg to active feature_columns so training subset works cleanly
    feat_set = set(req.feature_columns)
    for list_attr in (
        "numeric_impute_columns",
        "categorical_impute_columns",
        "encode_columns",
        "scale_columns",
        "log_transform_columns",
        "binning_columns",
        "polynomial_columns",
        "interaction_columns",
    ):
        val = getattr(prep_cfg, list_attr)
        if val is not None:
            filtered_list = [c for c in val if c in feat_set]
            setattr(prep_cfg, list_attr, filtered_list if list_attr in {
                "log_transform_columns", "binning_columns", "polynomial_columns", "interaction_columns"
            } else (filtered_list or None))

    models_dir = session_store.get_models_dir(session_id, base_dir=base_dir)
    X_all = work_df[req.feature_columns].copy()
    numeric_feats, _ = split_column_types(X_all)
    feature_types = {col: ("numeric" if col in numeric_feats else "categorical") for col in req.feature_columns}

    # --- CLUSTERING ---
    if req.problem_type == "clustering":
        for mk in req.models:
            if mk not in CLUSTERING_MODELS:
                raise MLLabValidationError(f"Model '{mk}' is not valid for clustering.")

        prep_cfg.target_column = None
        prep_cfg.imbalance_method = "none"
        if prep_cfg.feature_selection in {"select_k_best", "model_importance"}:
            prep_cfg.feature_selection = "none"

        try:
            pre_pipe, _ = preprocessing_service.build_unfitted_pipeline(
                X_train=X_all,
                config=prep_cfg,
                resolved_problem_type=None,
                allow_empty=True,
            )
            X_proc = np.asarray(pre_pipe.fit_transform(X_all))
        except preprocessing_service.PreprocessingValidationError as exc:
            raise MLLabValidationError(exc.message) from exc

        if X_proc.shape[0] < 3:
            raise MLLabValidationError("At least 3 rows are required for clustering.")

        results: list[TrainedModelResult] = []
        for mk in req.models:
            meta = CLUSTERING_MODELS[mk]
            est, _ = _create_estimator("clustering", mk, req, False, len(X_proc))
            if mk in {"kmeans", "hierarchical"} and req.n_clusters >= len(X_proc):
                raise MLLabValidationError(
                    f"n_clusters ({req.n_clusters}) must be less than the number of samples ({len(X_proc)})."
                )
            labels = est.fit_predict(X_proc)
            unique_non_noise = {int(l) for l in labels if l != -1}
            noise_count = int(np.sum(labels == -1))

            sil = None
            db = None
            note = None
            if len(unique_non_noise) < 2 or len(unique_non_noise) >= len(X_proc):
                note = "Silhouette and Davies-Bouldin require at least 2 clusters (and fewer clusters than samples)."
            else:
                valid_mask = labels != -1
                if int(np.sum(valid_mask)) >= 3 and len(set(labels[valid_mask])) >= 2:
                    sil = round(float(silhouette_score(X_proc[valid_mask], labels[valid_mask])), 4)
                    db = round(float(davies_bouldin_score(X_proc[valid_mask], labels[valid_mask])), 4)
                else:
                    note = "Insufficient non-noise points to compute cluster metrics."

            model_id = uuid.uuid4().hex[:12]
            pca_chart = _build_pca_cluster_chart(X_proc, labels, meta["name"])
            metrics = {
                "silhouette": sil,
                "davies_bouldin": db,
                "n_clusters_found": len(unique_non_noise),
                "noise_points": noise_count,
            }

            full_pipe = ImbPipeline(steps=list(pre_pipe.steps) + [("estimator", est)])
            info = SavedModelInfo(
                model_id=model_id,
                model_key=mk,
                model_name=meta["name"],
                problem_type="clustering",
                target_column=None,
                feature_columns=req.feature_columns,
                feature_types=feature_types,
                class_names=None,
                metrics=metrics,
                created_at=datetime.now(timezone.utc).isoformat(),
            )
            _save_model_artifact(
                models_dir,
                model_id,
                {
                    "pipeline": full_pipe,
                    "feature_columns": req.feature_columns,
                    "feature_types": feature_types,
                    "target_column": None,
                    "problem_type": "clustering",
                    "label_encoder": None,
                    "class_names": None,
                    "metrics": metrics,
                    "training_settings": req.model_dump(),
                },
                info,
            )
            results.append(
                TrainedModelResult(
                    model_id=model_id,
                    model_key=mk,
                    model_name=meta["name"],
                    category="clustering",
                    metrics=metrics,
                    pca_chart=pca_chart,
                    metric_note=note,
                )
            )

        comp_metric = req.comparison_metric or "silhouette"
        valid_best = [r for r in results if r.metrics.get(comp_metric) is not None]
        best = (
            (min(valid_best, key=lambda r: r.metrics[comp_metric]) if comp_metric in LOWER_IS_BETTER_METRICS else max(valid_best, key=lambda r: r.metrics[comp_metric]))
            if valid_best
            else None
        )
        response = MLTrainResponse(
            problem_type="clustering",
            target_column=None,
            feature_columns=req.feature_columns,
            comparison_metric=comp_metric,
            best_model_id=best.model_id if best else None,
            best_model_name=best.model_name if best else None,
            ensemble_comparison_text="Clustering is unsupervised; ensemble vs. individual comparison applies to supervised tasks.",
            results=results,
            training_settings=req.model_dump(),
        )
        session_store.save_last_ml_run(session_id, response.model_dump(), base_dir=base_dir)
        return response

    # --- SUPERVISED (CLASSIFICATION / REGRESSION) ---
    if not req.target_column or req.target_column not in work_df.columns:
        raise MLLabValidationError("A valid target_column is required for classification and regression.")
    if req.target_column in req.feature_columns:
        raise MLLabValidationError("target_column cannot also be in feature_columns.")

    registry = CLASSIFICATION_MODELS if req.problem_type == "classification" else REGRESSION_MODELS
    for mk in req.models:
        if mk not in registry:
            raise MLLabValidationError(f"Model '{mk}' is not valid for {req.problem_type}.")

    sup_df = work_df[req.feature_columns + [req.target_column]].dropna(subset=[req.target_column]).reset_index(drop=True)
    if len(sup_df) < 6:
        raise MLLabValidationError("At least 6 rows with non-null target values are required.")

    X = sup_df[req.feature_columns]
    y_raw = sup_df[req.target_column]

    label_encoder: LabelEncoder | None = None
    class_names: list[str] | None = None
    if req.problem_type == "classification":
        if y_raw.nunique() < 2:
            raise MLLabValidationError("Classification target must have at least 2 distinct classes.")
        vc = y_raw.value_counts()
        stratify = y_raw if (vc >= 2).all() else None
        X_train, X_test, y_train_raw, y_test_raw = train_test_split(
            X, y_raw, test_size=req.test_size, random_state=req.random_state, stratify=stratify
        )
        label_encoder = LabelEncoder()
        y_train = label_encoder.fit_transform(y_train_raw.astype(str))
        if not set(y_test_raw.astype(str)).issubset(set(label_encoder.classes_)):
            raise MLLabValidationError("Test split contains classes absent from training split.")
        y_test = label_encoder.transform(y_test_raw.astype(str))
        class_names = [str(c) for c in label_encoder.classes_]

        min_train_cls = int(np.bincount(y_train).min())
        effective_cv = min(req.cv_folds, min_train_cls)
        if effective_cv < 2:
            raise MLLabValidationError("Training split has fewer than 2 samples in a class; cannot run cross-validation.")
        cv_splitter = StratifiedKFold(n_splits=effective_cv, shuffle=True, random_state=req.random_state)
        cv_scoring = "f1_weighted"
    else:
        if not (pd.api.types.is_numeric_dtype(y_raw) and not pd.api.types.is_bool_dtype(y_raw)):
            raise MLLabValidationError(f"Regression requires a numeric target; '{req.target_column}' is '{y_raw.dtype}'.")
        X_train, X_test, y_train_raw, y_test_raw = train_test_split(
            X, y_raw, test_size=req.test_size, random_state=req.random_state
        )
        y_train = y_train_raw.to_numpy(dtype=float)
        y_test = y_test_raw.to_numpy(dtype=float)
        effective_cv = min(req.cv_folds, len(X_train))
        cv_splitter = KFold(n_splits=effective_cv, shuffle=True, random_state=req.random_state)
        cv_scoring = "r2"

    prep_cfg.target_column = req.target_column
    prep_cfg.problem_type = req.problem_type
    if req.problem_type == "regression":
        prep_cfg.imbalance_method = "none"

    try:
        base_pre_pipe, _ = preprocessing_service.build_unfitted_pipeline(
            X_train=X_train,
            config=prep_cfg,
            resolved_problem_type=req.problem_type,
            y_train=y_train,
            allow_empty=True,
        )
    except preprocessing_service.PreprocessingValidationError as exc:
        raise MLLabValidationError(exc.message) from exc

    use_cw = req.problem_type == "classification" and prep_cfg.imbalance_method == "class_weight"
    results = []

    for mk in req.models:
        meta = registry[mk]
        est, param_grid = _create_estimator(req.problem_type, mk, req, use_cw, len(X_train))
        full_pipe = ImbPipeline(steps=list(base_pre_pipe.steps) + [("estimator", est)])

        best_params: dict[str, Any] | None = None
        best_cv_score: float | None = None

        try:
            if req.tuning_method != "none" and param_grid:
                if req.tuning_method == "grid":
                    search = GridSearchCV(
                        full_pipe,
                        param_grid=param_grid,
                        cv=cv_splitter,
                        scoring=cv_scoring,
                        n_jobs=1,
                    )
                else:
                    search = RandomizedSearchCV(
                        full_pipe,
                        param_distributions=param_grid,
                        n_iter=min(6, sum(len(v) for v in param_grid.values())),
                        cv=cv_splitter,
                        scoring=cv_scoring,
                        random_state=req.random_state,
                        n_jobs=1,
                    )
                search.fit(X_train, y_train)
                fitted_pipe = search.best_estimator_
                best_params = {k.replace("estimator__", ""): _to_json_safe(v) for k, v in search.best_params_.items()}
                best_cv_score = round(float(search.best_score_), 4)
                cv_mean = best_cv_score
                cv_std = 0.0
            else:
                cv_scores = cross_val_score(full_pipe, X_train, y_train, cv=cv_splitter, scoring=cv_scoring, n_jobs=1)
                cv_mean = round(float(np.mean(cv_scores)), 4)
                cv_std = round(float(np.std(cv_scores)), 4)
                fitted_pipe = full_pipe.fit(X_train, y_train)
        except Exception as exc:
            logger.exception("Training failed for model %s", mk)
            raise MLLabValidationError(f"Training failed for '{meta['name']}': {exc}") from exc

        y_pred = fitted_pipe.predict(X_test)
        metrics: dict[str, Any] = {}
        cm_list = None
        roc_data = None
        roc_note = None

        if req.problem_type == "classification":
            is_binary = len(class_names or []) == 2
            avg = "binary" if is_binary else "weighted"
            metrics = {
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, average=avg, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, average=avg, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred, average=avg, zero_division=0)), 4),
                "roc_auc": None,
            }
            cm_list = confusion_matrix(y_test, y_pred).tolist()

            if hasattr(fitted_pipe, "predict_proba"):
                try:
                    probs = fitted_pipe.predict_proba(X_test)
                    if is_binary and len(np.unique(y_test)) == 2:
                        auc_val = roc_auc_score(y_test, probs[:, 1])
                        fpr, tpr, _ = roc_curve(y_test, probs[:, 1])
                        metrics["roc_auc"] = round(float(auc_val), 4)
                        roc_fig = go.Figure(
                            data=[
                                go.Scatter(x=fpr.tolist(), y=tpr.tolist(), mode="lines", name=f"AUC = {metrics['roc_auc']}"),
                                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "gray"}, name="Random"),
                            ]
                        )
                        roc_fig.update_layout(
                            title=f"ROC Curve — {meta['name']}",
                            xaxis_title="False Positive Rate",
                            yaxis_title="True Positive Rate",
                            template="plotly_white",
                        )
                        roc_data = json.loads(roc_fig.to_json())
                    elif not is_binary and len(np.unique(y_test)) == len(class_names or []):
                        metrics["roc_auc"] = round(float(roc_auc_score(y_test, probs, multi_class="ovr", average="weighted")), 4)
                        roc_note = "Multiclass ROC AUC computed via OvR; 2D ROC curve plot is shown for binary classification."
                    else:
                        roc_note = "ROC AUC unavailable because test split does not contain all classes."
                except Exception:
                    roc_note = "ROC AUC could not be computed for this test split."
            else:
                roc_note = f"{meta['name']} does not expose probability estimates for ROC/AUC."
        else:
            mse = float(mean_squared_error(y_test, y_pred))
            metrics = {
                "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
                "mse": round(mse, 4),
                "rmse": round(float(np.sqrt(mse)), 4),
                "r2": round(float(r2_score(y_test, y_pred)), 4),
            }

        fi_chart, fi_note = _extract_feature_importance(fitted_pipe, meta["name"])
        model_id = uuid.uuid4().hex[:12]

        info = SavedModelInfo(
            model_id=model_id,
            model_key=mk,
            model_name=meta["name"],
            problem_type=req.problem_type,
            target_column=req.target_column,
            feature_columns=req.feature_columns,
            feature_types=feature_types,
            class_names=class_names,
            metrics=metrics,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        _save_model_artifact(
            models_dir,
            model_id,
            {
                "pipeline": fitted_pipe,
                "feature_columns": req.feature_columns,
                "feature_types": feature_types,
                "target_column": req.target_column,
                "problem_type": req.problem_type,
                "label_encoder": label_encoder,
                "class_names": class_names,
                "metrics": metrics,
                "training_settings": req.model_dump(),
            },
            info,
        )

        results.append(
            TrainedModelResult(
                model_id=model_id,
                model_key=mk,
                model_name=meta["name"],
                category=meta["category"],
                ensemble_family=meta["family"],
                metrics=metrics,
                cv_score_mean=cv_mean,
                cv_score_std=cv_std,
                best_params=best_params,
                best_cv_score=best_cv_score,
                confusion_matrix=cm_list,
                class_labels=class_names,
                roc_curve_data=roc_data,
                roc_note=roc_note,
                feature_importance_chart=fi_chart,
                feature_importance_note=fi_note,
            )
        )

    default_metric = "f1" if req.problem_type == "classification" else "r2"
    comp_metric = req.comparison_metric or default_metric
    valid_best = [r for r in results if r.metrics.get(comp_metric) is not None]
    best = (
        (min(valid_best, key=lambda r: r.metrics[comp_metric]) if comp_metric in LOWER_IS_BETTER_METRICS else max(valid_best, key=lambda r: r.metrics[comp_metric]))
        if valid_best
        else None
    )

    response = MLTrainResponse(
        problem_type=req.problem_type,
        target_column=req.target_column,
        feature_columns=req.feature_columns,
        comparison_metric=comp_metric,
        best_model_id=best.model_id if best else None,
        best_model_name=best.model_name if best else None,
        ensemble_comparison_text=_generate_ensemble_comparison_text(results, comp_metric),
        results=results,
        training_settings=req.model_dump(),
    )
    session_store.save_last_ml_run(session_id, response.model_dump(), base_dir=base_dir)
    return response


def list_saved_models(session_id: str, base_dir: Path | None = None) -> list[SavedModelInfo]:
    """List all saved models in the active session."""
    models_dir = session_store.get_models_dir(session_id, base_dir=base_dir)
    items: list[SavedModelInfo] = []
    for meta_path in sorted(models_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        items.append(SavedModelInfo(**json.loads(meta_path.read_text(encoding="utf-8"))))
    return items


def load_saved_model(session_id: str, model_id: str, base_dir: Path | None = None) -> tuple[dict[str, Any], Path]:
    """Load a saved joblib model artifact from the active session."""
    _validate_model_id(model_id)
    models_dir = session_store.get_models_dir(session_id, base_dir=base_dir)
    model_path = models_dir / f"{model_id}.joblib"
    if not model_path.exists():
        raise MLLabValidationError("Model not found in this session.", status_code=404)
    return joblib.load(model_path), model_path


def predict_manual_row(
    session_id: str,
    model_id: str,
    row: dict[str, Any],
    base_dir: Path | None = None,
) -> ManualPredictResponse:
    """Validate manual input against training features and run inference without refitting."""
    artifact, _ = load_saved_model(session_id, model_id, base_dir=base_dir)
    feature_cols: list[str] = artifact["feature_columns"]
    feature_types: dict[str, str] = artifact["feature_types"]
    pipeline: ImbPipeline = artifact["pipeline"]
    problem_type: str = artifact["problem_type"]
    label_encoder: LabelEncoder | None = artifact.get("label_encoder")

    cleaned_row: dict[str, Any] = {}
    for col in feature_cols:
        if col not in row:
            raise MLLabValidationError(f"Missing required feature '{col}'.")
        val = row[col]
        if feature_types.get(col) == "numeric":
            if val is None or val == "":
                cleaned_row[col] = np.nan
            else:
                try:
                    cleaned_row[col] = float(val)
                except (TypeError, ValueError) as exc:
                    raise MLLabValidationError(f"Feature '{col}' expects a numeric value.") from exc
        else:
            cleaned_row[col] = None if val is None or val == "" else str(val)

    input_df = pd.DataFrame([cleaned_row], columns=feature_cols)
    pred = pipeline.predict(input_df)[0]

    probs_dict: dict[str, float] | None = None
    if problem_type == "classification" and label_encoder is not None:
        pred_out: Any = str(label_encoder.inverse_transform([int(pred)])[0])
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(input_df)[0]
            probs_dict = {
                str(cls): round(float(p), 4)
                for cls, p in zip(label_encoder.classes_, probs)
            }
    elif problem_type == "clustering":
        pred_out = int(pred)
    else:
        pred_out = round(float(pred), 4)

    meta_path = (session_store.get_models_dir(session_id, base_dir=base_dir)) / f"{model_id}.json"
    model_name = json.loads(meta_path.read_text(encoding="utf-8")).get("model_name", model_id)

    return ManualPredictResponse(
        model_id=model_id,
        model_name=model_name,
        problem_type=problem_type,
        prediction=pred_out,
        probabilities=probs_dict,
    )


def predict_from_dataframe(
    session_id: str,
    model_id: str,
    df: pd.DataFrame,
    base_dir: Path | None = None,
) -> FilePredictResponse:
    """Validate uploaded DataFrame columns and run batch inference without refitting."""
    artifact, _ = load_saved_model(session_id, model_id, base_dir=base_dir)
    feature_cols: list[str] = artifact["feature_columns"]
    pipeline: ImbPipeline = artifact["pipeline"]
    problem_type: str = artifact["problem_type"]
    label_encoder: LabelEncoder | None = artifact.get("label_encoder")

    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise MLLabValidationError(
            f"Uploaded file is missing required training feature(s): {', '.join(missing_cols)}."
        )

    sub_df = df[feature_cols].head(500).copy()
    preds = pipeline.predict(sub_df)

    if problem_type == "classification" and label_encoder is not None:
        pred_values = [str(v) for v in label_encoder.inverse_transform(preds.astype(int))]
    elif problem_type == "clustering":
        pred_values = [int(v) for v in preds]
    else:
        pred_values = [round(float(v), 4) for v in preds]

    rows_out: list[dict[str, Any]] = []
    for idx, p_val in enumerate(pred_values):
        row_dict = {col: _to_json_safe(sub_df.iloc[idx][col]) for col in feature_cols}
        row_dict["prediction"] = p_val
        rows_out.append(row_dict)

    meta_path = (session_store.get_models_dir(session_id, base_dir=base_dir)) / f"{model_id}.json"
    model_name = json.loads(meta_path.read_text(encoding="utf-8")).get("model_name", model_id)

    return FilePredictResponse(
        model_id=model_id,
        model_name=model_name,
        problem_type=problem_type,
        rows_predicted=len(rows_out),
        predictions=rows_out,
    )
