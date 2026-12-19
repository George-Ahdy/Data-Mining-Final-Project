"""Phase 7 tests for CKD and Diabetes model registry, validation, lazy loading, and predictions."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.services import model_registry, session_store


class _DummyDiabetesModel:
    """Lightweight mock matching RandomForestClassifier interface for fast unit tests."""

    classes_ = np.array([0.0, 1.0])

    def predict(self, df):
        # Return 1.0 if BMI >= 30 else 0.0
        return np.array([1.0 if float(df["BMI"].iloc[0]) >= 30.0 else 0.0])

    def predict_proba(self, df):
        if float(df["BMI"].iloc[0]) >= 30.0:
            return np.array([[0.2, 0.8]])
        return np.array([[0.85, 0.15]])


@pytest.fixture()
def disease_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Authenticated TestClient with isolated session directory."""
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
        yield client, app, sessions_dir

    if sessions_dir.exists():
        shutil.rmtree(sessions_dir, ignore_errors=True)


def _valid_ckd_payload() -> dict:
    return {
        "age": 48,
        "blood_pressure": 80,
        "specific_gravity": 1.02,
        "albumin": 1,
        "sugar": 0,
        "red_blood_cells": 1,
        "pus_cell": 1,
        "pus_cell_clumps": 0,
        "bacteria": 0,
        "blood_glucose_random": 121,
        "blood_urea": 36,
        "serum_creatinine": 1.2,
        "sodium": 138,
        "potassium": 4.4,
        "haemoglobin": 15.4,
        "packed_cell_volume": 44,
        "white_blood_cell_count": 7800,
        "red_blood_cell_count": 5.2,
        "hypertension": 1,
        "diabetes_mellitus": 1,
        "coronary_artery_disease": 0,
        "appetite": 0,
        "peda_edema": 0,
        "aanemia": 0,
    }


def _valid_diabetes_payload() -> dict:
    return {
        "HighBP": 1,
        "HighChol": 1,
        "CholCheck": 1,
        "BMI": 32.5,
        "Smoker": 0,
        "Stroke": 0,
        "HeartDiseaseorAttack": 0,
        "PhysActivity": 1,
        "Fruits": 1,
        "Veggies": 1,
        "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1,
        "NoDocbcCost": 0,
        "GenHlth": 3,
        "MentHlth": 2,
        "PhysHlth": 0,
        "DiffWalk": 0,
        "Sex": 1,
        "Age": 8,
        "Education": 5,
        "Income": 6,
    }


def test_disease_routes_require_auth():
    """Disease pages and predict APIs must block unauthenticated requests."""
    app = create_app()
    with TestClient(app) as client:
        for page in ["/diseases", "/ckd", "/diabetes", "/pneumonia"]:
            resp = client.get(page, follow_redirects=False)
            assert resp.status_code == 303
            assert resp.headers["location"] == "/login"

        for ep in ["/ckd/predict", "/diabetes/predict"]:
            resp = client.post(ep, json={"features": {"a": 1}})
            assert resp.status_code == 401


def test_registry_eager_ckd_and_lazy_diabetes_not_loaded_on_startup(disease_client):
    """CKD loads eagerly at startup; Diabetes stays unloaded even after visiting /diseases and /diabetes."""
    client, app, _ = disease_client
    reg = app.state.model_registry
    statuses = reg.list_statuses()

    assert statuses["ckd"]["status"] == "ready"
    assert statuses["diabetes"]["status"] == "unloaded"
    assert reg.get_bundle_info("diabetes").model is None

    assert client.get("/diseases").status_code == 200
    assert client.get("/ckd").status_code == 200
    assert client.get("/diabetes").status_code == 200

    # Diabetes must STILL be unloaded after GET /diseases and GET /diabetes
    assert reg.get_bundle_info("diabetes").status == "unloaded"
    assert reg.get_bundle_info("diabetes").model is None


def test_ckd_real_model_prediction_feature_order_and_session_persistence(disease_client):
    """Run real CKD prediction with shuffled key order and verify output + session persistence."""
    client, _, sessions_dir = disease_client
    payload = _valid_ckd_payload()
    # Reverse key order to verify exact feature ordering is enforced before predict()
    shuffled = dict(reversed(list(payload.items())))

    resp = client.post("/ckd/predict", json={"features": shuffled})
    assert resp.status_code == 200
    body = resp.json()
    assert body["disease"] == "ckd"
    assert body["label"] in {"CKD", "Not CKD"}
    assert 0.0 <= body["probability"] <= 1.0
    assert set(body["probabilities"].keys()) == {"CKD", "Not CKD"}
    assert "Medical Disclaimer" in body["disclaimer"]

    sid = resp.cookies["lab_session_id"]
    saved = session_store.load_disease_prediction(sid, "ckd", base_dir=sessions_dir)
    assert saved is not None
    assert saved["label"] == body["label"]


def test_ckd_input_validation_errors(disease_client):
    """Reject missing features, extra features, empty values, invalid types, and out-of-set binaries."""
    client, _, _ = disease_client
    base = _valid_ckd_payload()

    # Missing feature
    missing = dict(base)
    missing.pop("age")
    assert client.post("/ckd/predict", json={"features": missing}).status_code == 400

    # Extra unknown feature
    extra = dict(base, unknown_col=123)
    assert client.post("/ckd/predict", json={"features": extra}).status_code == 400

    # Missing/null value
    empty_val = dict(base)
    empty_val["age"] = ""
    assert client.post("/ckd/predict", json={"features": empty_val}).status_code == 400

    # Non-numeric value
    bad_type = dict(base)
    bad_type["age"] = "forty-eight"
    assert client.post("/ckd/predict", json={"features": bad_type}).status_code == 400

    # Invalid binary value (2 not in [0, 1])
    bad_bin = dict(base)
    bad_bin["hypertension"] = 2
    assert client.post("/ckd/predict", json={"features": bad_bin}).status_code == 400


def test_diabetes_lazy_load_once_with_thread_lock_and_prediction(
    disease_client, monkeypatch: pytest.MonkeyPatch
):
    """Verify Diabetes lazy-loads at most once under concurrent requests and returns valid predictions."""
    client, app, _ = disease_client
    reg = app.state.model_registry
    diab_bundle = reg.get_bundle_info("diabetes")
    assert diab_bundle.status == "unloaded"

    load_calls = 0
    real_joblib_load = model_registry.joblib.load

    def _patched_load(path):
        nonlocal load_calls
        if Path(path).name == "random_forest_diabetes.pkl":
            load_calls += 1
            return _DummyDiabetesModel()
        return real_joblib_load(path)

    monkeypatch.setattr(model_registry.joblib, "load", _patched_load)

    payload = _valid_diabetes_payload()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(client.post, "/diabetes/predict", json={"features": payload})
            for _ in range(4)
        ]
        responses = [f.result() for f in futures]

    assert all(r.status_code == 200 for r in responses)
    assert load_calls == 1
    assert diab_bundle.status == "ready"
    first = responses[0].json()
    assert first["label"] == "Diabetes"
    assert first["probability"] == 0.8


def test_model_loading_failure_isolation(tmp_path: Path):
    """A missing/corrupt model for one disease must not prevent the other disease from working."""
    models_root = tmp_path / "models"
    (models_root / "ckd").mkdir(parents=True)
    (models_root / "diabetes").mkdir(parents=True)

    # Copy valid CKD files, leave Diabetes .pkl missing
    shutil.copy("models/ckd/feature_schema.json", models_root / "ckd" / "feature_schema.json")
    shutil.copy("models/ckd/meta.json", models_root / "ckd" / "meta.json")
    shutil.copy("models/ckd/best_ckd_model.pkl", models_root / "ckd" / "best_ckd_model.pkl")
    shutil.copy("models/diabetes/feature_schema.json", models_root / "diabetes" / "feature_schema.json")
    shutil.copy("models/diabetes/meta.json", models_root / "diabetes" / "meta.json")

    reg = model_registry.ModelRegistry(models_root=models_root)
    reg.initialize()

    assert reg.get_bundle_info("ckd").status == "ready"
    assert reg.get_bundle_info("diabetes").status == "unloaded"

    with pytest.raises(model_registry.ModelRegistryError) as exc_info:
        reg.get_ready_bundle("diabetes")
    assert exc_info.value.status_code == 503
    assert reg.get_bundle_info("diabetes").status == "error"
