"""Tests for downloadable PDF disease prediction reports (CKD, Diabetes, Pneumonia)."""

import base64
from io import BytesIO
import json
from pathlib import Path
import shutil
import zlib

import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.services import model_registry, pdf_report_service, session_store, tabular_predictor


class _DummyDiabetesModel:
    classes_ = np.array([0.0, 1.0])

    def predict(self, df):
        return np.array([1.0 if float(df["BMI"].iloc[0]) >= 30.0 else 0.0])

    def predict_proba(self, df):
        if float(df["BMI"].iloc[0]) >= 30.0:
            return np.array([[0.25, 0.75]])
        return np.array([[0.9, 0.1]])


class _DummyPneumoniaModel:
    def predict(self, batch, verbose=0):
        return np.array([[0.82]], dtype=np.float32)


def _make_png_bytes(size=(420, 310), color=(140, 140, 140)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _extract_pdf_streams_text(pdf_bytes: bytes) -> str:
    """Decompress FlateDecode PDF content streams for text assertions without external PDF readers."""
    chunks = [pdf_bytes.decode("latin-1", errors="ignore")]
    start = 0
    while True:
        s_idx = pdf_bytes.find(b"stream", start)
        if s_idx == -1:
            break
        e_idx = pdf_bytes.find(b"endstream", s_idx)
        if e_idx == -1:
            break
        raw = pdf_bytes[s_idx + 6 : e_idx].lstrip(b"\r\n").rstrip(b"\r\n")
        try:
            chunks.append(zlib.decompress(raw).decode("latin-1", errors="ignore"))
        except Exception:
            pass
        start = e_idx + 9
    return "\n".join(chunks)


@pytest.fixture()
def pdf_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
        "potassium": 4.5,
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
        "BMI": 31,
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
        "PhysHlth": 5,
        "DiffWalk": 0,
        "Sex": 1,
        "Age": 8,
        "Education": 5,
        "Income": 6,
    }


def test_pdf_endpoints_require_auth():
    app = create_app()
    with TestClient(app) as client:
        for url in ("/ckd/report/pdf", "/diabetes/report/pdf", "/pneumonia/report/pdf"):
            resp = client.get(url)
            assert resp.status_code == 401


def test_pdf_endpoints_return_404_when_no_prediction_exists(pdf_client):
    client, _, _ = pdf_client
    for url in ("/ckd/report/pdf", "/diabetes/report/pdf", "/pneumonia/report/pdf"):
        resp = client.get(url)
        assert resp.status_code == 404


def test_ckd_pdf_report_generation_no_reinference_and_reload_button(
    pdf_client, monkeypatch: pytest.MonkeyPatch
):
    client, _, sessions_dir = pdf_client
    r_pred = client.post("/ckd/predict", json={"features": _valid_ckd_payload()})
    assert r_pred.status_code == 200

    # Verify timestamp + input_features persisted
    saved_files = list(sessions_dir.glob("*/disease_predictions.json"))
    assert len(saved_files) == 1
    saved = json.loads(saved_files[0].read_text(encoding="utf-8"))
    assert saved["ckd"]["predicted_at"]
    assert saved["ckd"]["input_features"]["age"] == 48

    # Ensure PDF download does NOT invoke predict_disease
    monkeypatch.setattr(
        tabular_predictor,
        "predict_disease",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Inference must not run during PDF export")),
    )

    r_pdf = client.get("/ckd/report/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    assert r_pdf.content.startswith(b"%PDF-")

    extracted = _extract_pdf_streams_text(r_pdf.content)
    assert "Chronic Kidney Disease" in extracted
    assert "Medical Disclaimer" in extracted
    assert "7800" in extracted

    # Reload page should keep download button visible (not d-none)
    r_page = client.get("/ckd")
    assert r_page.status_code == 200
    assert 'href="/ckd/report/pdf"' in r_page.text
    assert 'id="downloadPdfBtn"' in r_page.text


def test_diabetes_pdf_report_generation_without_reinference(
    pdf_client, monkeypatch: pytest.MonkeyPatch
):
    client, app, _ = pdf_client
    orig_load = model_registry.joblib.load
    monkeypatch.setattr(
        model_registry.joblib,
        "load",
        lambda path: _DummyDiabetesModel() if "random_forest_diabetes.pkl" in str(path) else orig_load(path),
    )

    r_pred = client.post("/diabetes/predict", json={"features": _valid_diabetes_payload()})
    assert r_pred.status_code == 200
    assert app.state.model_registry.get_bundle_info("diabetes").status == "ready"

    monkeypatch.setattr(
        tabular_predictor,
        "predict_disease",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Inference must not run during PDF export")),
    )
    r_pdf = client.get("/diabetes/report/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF-")
    extracted = _extract_pdf_streams_text(r_pdf.content)
    assert "Diabetes Risk Prediction Report" in extracted
    assert "75.00%" in extracted


def test_pneumonia_pdf_preserves_original_and_gradcam_images(
    pdf_client, monkeypatch: pytest.MonkeyPatch
):
    client, app, sessions_dir = pdf_client
    svc = app.state.pneumonia_service

    def _mock_load():
        svc.model = _DummyPneumoniaModel()
        svc.status = "ready"

    gradcam_png = _make_png_bytes(size=(299, 299), color=(20, 120, 220))
    gradcam_b64 = base64.b64encode(gradcam_png).decode("ascii")

    monkeypatch.setattr(svc, "_ensure_loaded", _mock_load)
    monkeypatch.setattr(
        svc,
        "_try_generate_gradcam",
        lambda batch, resized: (True, gradcam_b64, "Grad-CAM computed from layer 'mixed10'."),
    )

    orig_bytes = _make_png_bytes(size=(420, 310), color=(200, 200, 200))
    r_pred = client.post(
        "/pneumonia/predict?include_gradcam=true",
        files={"file": ("patient_xray.png", orig_bytes, "image/png")},
    )
    assert r_pred.status_code == 200

    # Verify original dimensions (420x310) were preserved, NOT 299x299
    orig_saved = list(sessions_dir.glob("*/pneumonia_original.png"))
    grad_saved = list(sessions_dir.glob("*/pneumonia_gradcam.png"))
    assert len(orig_saved) == 1
    assert len(grad_saved) == 1
    with Image.open(orig_saved[0]) as im:
        assert im.size == (420, 310)

    # Ensure PDF export does not trigger model prediction
    with monkeypatch.context() as mp:
        mp.setattr(svc, "predict_image", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No re-inference")))
        r_pdf = client.get("/pneumonia/report/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF-")
    extracted = _extract_pdf_streams_text(r_pdf.content)
    assert "Pneumonia" in extracted
    assert "patient_xray.png" in extracted

    # Running a new prediction without Grad-CAM should remove stale pneumonia_gradcam.png
    r_pred2 = client.post(
        "/pneumonia/predict?include_gradcam=false",
        files={"file": ("patient_xray_2.png", orig_bytes, "image/png")},
    )
    assert r_pred2.status_code == 200
    assert len(list(sessions_dir.glob("*/pneumonia_gradcam.png"))) == 0


def test_pdf_session_isolation_and_backward_compatibility(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr(session_store, "DATA_ROOT", sessions_dir)
    app = create_app()
    settings = get_settings()

    with TestClient(app) as client_a, TestClient(app) as client_b:
        for c in (client_a, client_b):
            c.post(
                "/auth/login",
                data={"username": settings.ADMIN_USERNAME, "password": settings.ADMIN_PASSWORD},
                follow_redirects=False,
            )

        r_pred = client_a.post("/ckd/predict", json={"features": _valid_ckd_payload()})
        assert r_pred.status_code == 200
        sid_a = client_a.cookies.get("lab_session_id")
        assert sid_a

        # Client B cannot access Client A's report even if passing session_id query param
        assert client_b.get("/ckd/report/pdf").status_code == 404
        assert client_b.get(f"/ckd/report/pdf?session_id={sid_a}").status_code == 404

    # Backward compatibility: legacy prediction without predicted_at or input_features
    legacy_pdf = pdf_report_service.build_disease_pdf_report(
        "ckd",
        {
            "disease": "ckd",
            "raw_class": "0",
            "label": "CKD",
            "probability": 0.85,
            "probabilities": {"CKD": 0.85, "Not CKD": 0.15},
            "interpretation": "Legacy entry",
            "disclaimer": tabular_predictor.MEDICAL_DISCLAIMER,
        },
    )
    assert legacy_pdf.startswith(b"%PDF-")

    if sessions_dir.exists():
        shutil.rmtree(sessions_dir, ignore_errors=True)
