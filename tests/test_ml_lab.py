"""Phase 5 tests for Machine Learning Lab training, ensembles, CV leakage prevention, tuning, and predictions."""

import io
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification, make_regression

from app.core.config import get_settings
from app.main import create_app
from app.services import session_store


@pytest.fixture()
def ml_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an authenticated TestClient with isolated session storage."""
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr(session_store, "DATA_ROOT", sessions_dir)
    app = create_app()
    settings = get_settings()

    with TestClient(app) as client:
        client.post(
            "/auth/login",
            data={"username": settings.ADMIN_USERNAME, "password": settings.ADMIN_PASSWORD},
            follow_redirects=False,
        )
        yield client, sessions_dir

    if sessions_dir.exists():
        shutil.rmtree(sessions_dir, ignore_errors=True)


def _upload_df(client: TestClient, df: pd.DataFrame, filename: str = "ml_data.csv") -> str:
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    resp = client.post(
        "/api/data/upload",
        files={"file": (filename, io.BytesIO(csv_bytes), "text/csv")},
    )
    assert resp.status_code == 200
    return resp.cookies["lab_session_id"]


def _classification_df(n_samples: int = 80) -> pd.DataFrame:
    X, y = make_classification(
        n_samples=n_samples,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        weights=[0.7, 0.3],
        random_state=42,
    )
    df = pd.DataFrame(X, columns=["f1", "f2", "f3", "f4"])
    df["cat_feat"] = np.where(df["f1"] > 0, "high", "low")
    df["target"] = np.where(y == 1, "yes", "no")
    return df


def _regression_df(n_samples: int = 70) -> pd.DataFrame:
    X, y = make_regression(
        n_samples=n_samples,
        n_features=3,
        noise=2.0,
        random_state=42,
    )
    df = pd.DataFrame(X, columns=["r1", "r2", "r3"])
    df["target"] = y
    return df


def test_ml_routes_require_auth():
    """ML Lab page and API endpoints must block unauthenticated requests."""
    app = create_app()
    with TestClient(app) as client:
        page_resp = client.get("/lab/ml", follow_redirects=False)
        assert page_resp.status_code == 303
        assert page_resp.headers["location"] == "/login"

        assert client.get("/api/ml/models").status_code == 401
        assert client.get("/api/ml/models/abc12345/download").status_code == 401
        assert client.post("/api/ml/train", json={}).status_code == 401
        assert client.post("/api/ml/models/abc12345/predict-manual", json={"row": {}}).status_code == 401


def test_classification_end_to_end_ensembles_and_predictions(ml_client):
    """Train individual & ensemble classifiers, check metrics/ROC/FI, download, and predict."""
    client, sessions_dir = ml_client
    df = _classification_df()
    sid = _upload_df(client, df, "cls.csv")
    orig_before, _ = session_store.load_original_dataset(sid, base_dir=sessions_dir)

    resp = client.post(
        "/api/ml/train",
        json={
            "problem_type": "classification",
            "target_column": "target",
            "feature_columns": ["f1", "f2", "f3", "f4", "cat_feat"],
            "models": [
                "logistic_regression",
                "decision_tree",
                "knn",
                "svm",
                "naive_bayes",
                "random_forest",
                "bagging",
                "adaboost",
                "gradient_boosting",
                "stacking",
            ],
            "cv_folds": 3,
            "comparison_metric": "f1",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 10
    assert body["best_model_id"] is not None
    assert "ensemble" in body["ensemble_comparison_text"].lower()

    rf_res = next(r for r in body["results"] if r["model_key"] == "random_forest")
    assert rf_res["category"] == "ensemble"
    assert rf_res["ensemble_family"] == "Bagging"
    assert set(["accuracy", "precision", "recall", "f1", "roc_auc"]).issubset(rf_res["metrics"].keys())
    assert rf_res["confusion_matrix"] is not None
    assert rf_res["roc_curve_data"] is not None
    assert rf_res["feature_importance_chart"] is not None

    knn_res = next(r for r in body["results"] if r["model_key"] == "knn")
    assert knn_res["category"] == "individual"
    assert knn_res["feature_importance_chart"] is None
    assert "not natively exposed" in knn_res["feature_importance_note"]

    # Download saved complete pipeline
    dl = client.get(f"/api/ml/models/{rf_res['model_id']}/download")
    assert dl.status_code == 200
    artifact = joblib.load(io.BytesIO(dl.content))
    assert "pipeline" in artifact
    assert artifact["feature_columns"] == ["f1", "f2", "f3", "f4", "cat_feat"]

    # Manual prediction
    manual = client.post(
        f"/api/ml/models/{rf_res['model_id']}/predict-manual",
        json={"row": {"f1": 1.2, "f2": -0.5, "f3": 0.3, "f4": 0.1, "cat_feat": "high"}},
    )
    assert manual.status_code == 200
    assert manual.json()["prediction"] in {"yes", "no"}
    assert set(manual.json()["probabilities"].keys()) == {"yes", "no"}

    # File prediction
    pred_csv = df[["f1", "f2", "f3", "f4", "cat_feat"]].head(5).to_csv(index=False).encode("utf-8")
    file_pred = client.post(
        f"/api/ml/models/{rf_res['model_id']}/predict-file",
        files={"file": ("new_rows.csv", io.BytesIO(pred_csv), "text/csv")},
    )
    assert file_pred.status_code == 200
    assert file_pred.json()["rows_predicted"] == 5

    # Missing required feature in file prediction -> 400
    bad_csv = b"f1,f2\n1.0,2.0\n"
    bad_pred = client.post(
        f"/api/ml/models/{rf_res['model_id']}/predict-file",
        files={"file": ("bad.csv", io.BytesIO(bad_csv), "text/csv")},
    )
    assert bad_pred.status_code == 400

    # Original dataset integrity preserved
    orig_after, _ = session_store.load_original_dataset(sid, base_dir=sessions_dir)
    pd.testing.assert_frame_equal(orig_after, orig_before)
    assert client.get("/lab/ml").status_code == 200


def test_regression_end_to_end_and_tuning(ml_client):
    """Train regression models with GridSearchCV and RandomizedSearchCV."""
    client, _ = ml_client
    _upload_df(client, _regression_df(), "reg.csv")

    resp = client.post(
        "/api/ml/train",
        json={
            "problem_type": "regression",
            "target_column": "target",
            "feature_columns": ["r1", "r2", "r3"],
            "models": [
                "linear_regression",
                "polynomial_regression",
                "decision_tree_regressor",
                "random_forest_regressor",
                "bagging_regressor",
                "adaboost_regressor",
                "gradient_boosting_regressor",
                "stacking_regressor",
            ],
            "cv_folds": 3,
            "tuning_method": "grid",
            "comparison_metric": "rmse",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 8
    dt_res = next(r for r in body["results"] if r["model_key"] == "decision_tree_regressor")
    assert dt_res["best_params"] is not None
    assert set(["mae", "mse", "rmse", "r2"]).issubset(dt_res["metrics"].keys())

    # RandomizedSearchCV check
    rand_resp = client.post(
        "/api/ml/train",
        json={
            "problem_type": "regression",
            "target_column": "target",
            "feature_columns": ["r1", "r2", "r3"],
            "models": ["random_forest_regressor"],
            "cv_folds": 3,
            "tuning_method": "random",
        },
    )
    assert rand_resp.status_code == 200
    assert rand_resp.json()["results"][0]["best_params"] is not None


def test_clustering_end_to_end_and_edge_cases(ml_client):
    """Train K-Means, DBSCAN, and Hierarchical clustering and verify PCA plot + metrics."""
    client, _ = ml_client
    df = _regression_df(45)[["r1", "r2", "r3"]]
    _upload_df(client, df, "clus.csv")

    resp = client.post(
        "/api/ml/train",
        json={
            "problem_type": "clustering",
            "feature_columns": ["r1", "r2", "r3"],
            "models": ["kmeans", "dbscan", "hierarchical"],
            "n_clusters": 3,
            "dbscan_eps": 0.8,
            "dbscan_min_samples": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["results"]) == 3
    km = next(r for r in body["results"] if r["model_key"] == "kmeans")
    assert km["metrics"]["silhouette"] is not None
    assert km["metrics"]["davies_bouldin"] is not None
    assert "data" in km["pca_chart"]

    # Noise-only DBSCAN handled gracefully without 500
    noise_resp = client.post(
        "/api/ml/train",
        json={
            "problem_type": "clustering",
            "feature_columns": ["r1", "r2", "r3"],
            "models": ["dbscan"],
            "dbscan_eps": 0.001,
            "dbscan_min_samples": 20,
        },
    )
    assert noise_resp.status_code == 200
    assert noise_resp.json()["results"][0]["metrics"]["silhouette"] is None
    assert noise_resp.json()["results"][0]["metric_note"] is not None


def test_phase4_preprocessing_reuse_and_sampler_inside_cv(ml_client):
    """Verify saved Phase 4 config is reused, not overwritten, and SMOTE runs inside CV folds."""
    client, _ = ml_client
    df = _classification_df(80)
    _upload_df(client, df, "reuse.csv")

    # Save Phase 4 config with SMOTE + MinMaxScaler
    save_resp = client.post(
        "/api/preprocessing/save",
        json={
            "target_column": "target",
            "scaler": "minmax",
            "imbalance_method": "smote",
        },
    )
    assert save_resp.status_code == 200

    # Train without passing preprocessing -> reuses saved Phase 4 config (SMOTE inside CV)
    train_resp = client.post(
        "/api/ml/train",
        json={
            "problem_type": "classification",
            "target_column": "target",
            "feature_columns": ["f1", "f2", "f3", "f4", "cat_feat"],
            "models": ["logistic_regression"],
            "cv_folds": 3,
        },
    )
    assert train_resp.status_code == 200
    model_id = train_resp.json()["results"][0]["model_id"]
    dl = client.get(f"/api/ml/models/{model_id}/download")
    artifact = joblib.load(io.BytesIO(dl.content))
    step_names = [name for name, _ in artifact["pipeline"].steps]
    assert "sampler" in step_names
    assert "encode_scale" in step_names

    # Override preprocessing for a run -> saved Phase 4 config must remain untouched
    override_resp = client.post(
        "/api/ml/train",
        json={
            "problem_type": "classification",
            "target_column": "target",
            "feature_columns": ["f1", "f2", "f3", "f4"],
            "models": ["logistic_regression"],
            "cv_folds": 3,
            "preprocessing": {"scaler": "standard", "imbalance_method": "none"},
        },
    )
    assert override_resp.status_code == 200
    saved_after = client.get("/api/preprocessing/config").json()
    assert saved_after["scaler"] == "minmax"
    assert saved_after["imbalance_method"] == "smote"


def test_invalid_ml_configs_and_session_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify invalid configs return 400 and models are strictly isolated across sessions."""
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr(session_store, "DATA_ROOT", sessions_dir)
    settings = get_settings()
    app = create_app()

    try:
        with TestClient(app) as c1, TestClient(app) as c2:
            for c in (c1, c2):
                c.post(
                    "/auth/login",
                    data={"username": settings.ADMIN_USERNAME, "password": settings.ADMIN_PASSWORD},
                    follow_redirects=False,
                )

            _upload_df(c1, _classification_df(40), "c1.csv")
            _upload_df(c2, _classification_df(40), "c2.csv")

            # Invalid: missing target for classification
            assert c1.post(
                "/api/ml/train",
                json={
                    "problem_type": "classification",
                    "feature_columns": ["f1", "f2"],
                    "models": ["logistic_regression"],
                },
            ).status_code == 400

            # Invalid: regression model requested for classification
            assert c1.post(
                "/api/ml/train",
                json={
                    "problem_type": "classification",
                    "target_column": "target",
                    "feature_columns": ["f1", "f2"],
                    "models": ["linear_regression"],
                },
            ).status_code == 400

            t1 = c1.post(
                "/api/ml/train",
                json={
                    "problem_type": "classification",
                    "target_column": "target",
                    "feature_columns": ["f1", "f2"],
                    "models": ["logistic_regression"],
                    "cv_folds": 3,
                },
            )
            assert t1.status_code == 200
            m1_id = t1.json()["results"][0]["model_id"]

            # Session 2 cannot list, download, or predict with Session 1's model
            assert c2.get("/api/ml/models").json() == []
            assert c2.get(f"/api/ml/models/{m1_id}/download").status_code == 404
            assert c2.post(
                f"/api/ml/models/{m1_id}/predict-manual",
                json={"row": {"f1": 0.1, "f2": 0.2}},
            ).status_code == 404
            # Path traversal model_id rejected
            assert c1.get("/api/ml/models/../../secret/download").status_code in {400, 404}
    finally:
        if sessions_dir.exists():
            shutil.rmtree(sessions_dir, ignore_errors=True)


def test_required_individual_and_ensemble_model_registries(ml_client):
    """Verify no duplicate registrations, strict Individual vs Ensemble separation, and comparison modes."""
    from app.schemas.ml_lab import MLTrainRequest
    from app.services.ml_lab_service import (
        CLASSIFICATION_MODELS,
        CLUSTERING_MODELS,
        REGRESSION_MODELS,
        _create_estimator,
    )

    expected_cls_ind = {"logistic_regression", "decision_tree", "knn", "svm", "naive_bayes"}
    expected_cls_ens = {"random_forest", "bagging", "adaboost", "gradient_boosting", "stacking"}
    assert {k for k, v in CLASSIFICATION_MODELS.items() if v["category"] == "individual"} == expected_cls_ind
    assert {k for k, v in CLASSIFICATION_MODELS.items() if v["category"] == "ensemble"} == expected_cls_ens
    assert {v["family"] for v in CLASSIFICATION_MODELS.values() if v["category"] == "ensemble"} == {
        "Bagging",
        "Boosting",
        "Stacking",
    }

    expected_reg_ind = {"linear_regression", "polynomial_regression", "decision_tree_regressor"}
    expected_reg_ens = {
        "random_forest_regressor",
        "bagging_regressor",
        "adaboost_regressor",
        "gradient_boosting_regressor",
        "stacking_regressor",
    }
    assert {k for k, v in REGRESSION_MODELS.items() if v["category"] == "individual"} == expected_reg_ind
    assert {k for k, v in REGRESSION_MODELS.items() if v["category"] == "ensemble"} == expected_reg_ens
    assert {v["family"] for v in REGRESSION_MODELS.values() if v["category"] == "ensemble"} == {
        "Bagging",
        "Boosting",
        "Stacking",
    }
    assert set(CLUSTERING_MODELS.keys()) == {"kmeans", "dbscan", "hierarchical"}

    # Verify no two keys in either registry instantiate identical estimator classes
    for ptype, reg in [("classification", CLASSIFICATION_MODELS), ("regression", REGRESSION_MODELS)]:
        dummy_req = MLTrainRequest(
            problem_type=ptype,
            target_column="target",
            feature_columns=["f1"],
            models=list(reg.keys()),
        )
        est_types = [type(_create_estimator(ptype, k, dummy_req, False, 50)[0]).__name__ for k in reg]
        # Polynomial Regression wraps LinearRegression in a Pipeline, so class names are all unique
        assert len(est_types) == len(set(est_types))

    # Verify /lab/ml renders both sections and every model appears once
    client, _ = ml_client
    _upload_df(client, _regression_df(50), "reg_check.csv")
    page = client.get("/lab/ml")
    assert page.status_code == 200
    assert "Individual Models" in page.text
    assert "Ensemble Models" in page.text
    assert "_ensemble" not in page.text

    # Individual-only selection
    ind_only = client.post(
        "/api/ml/train",
        json={
            "problem_type": "regression",
            "target_column": "target",
            "feature_columns": ["r1", "r2", "r3"],
            "models": ["linear_regression", "decision_tree_regressor"],
            "cv_folds": 3,
            "comparison_metric": "r2",
        },
    )
    assert ind_only.status_code == 200
    assert "No ensemble models were trained" in ind_only.json()["ensemble_comparison_text"]

    # Ensemble-only selection
    ens_only = client.post(
        "/api/ml/train",
        json={
            "problem_type": "regression",
            "target_column": "target",
            "feature_columns": ["r1", "r2", "r3"],
            "models": ["random_forest_regressor", "gradient_boosting_regressor"],
            "cv_folds": 3,
            "comparison_metric": "r2",
        },
    )
    assert ens_only.status_code == 200
    assert "No individual models were trained" in ens_only.json()["ensemble_comparison_text"]

    # Mixed comparison: best individual vs best ensemble (distinct estimators)
    mixed = client.post(
        "/api/ml/train",
        json={
            "problem_type": "regression",
            "target_column": "target",
            "feature_columns": ["r1", "r2", "r3"],
            "models": ["decision_tree_regressor", "random_forest_regressor", "gradient_boosting_regressor"],
            "cv_folds": 3,
            "comparison_metric": "r2",
        },
    )
    assert mixed.status_code == 200
    cats = {r["model_key"]: r["category"] for r in mixed.json()["results"]}
    assert cats["decision_tree_regressor"] == "individual"
    assert cats["random_forest_regressor"] == "ensemble"
    assert cats["gradient_boosting_regressor"] == "ensemble"
