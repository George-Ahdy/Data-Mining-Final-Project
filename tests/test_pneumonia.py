"""Phase 8 tests for Pneumonia image validation, preprocessing, lazy loading, and prediction."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.services import session_store
from app.services.pneumonia_service import DEFAULT_META_PATH, DEFAULT_MODEL_PATH, PneumoniaService


class _DummyKerasModel:
    """Lightweight mock matching Keras model.predict() interface for fast unit tests."""

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        # Return high pneumonia probability if mean normalized pixel > 0 else normal
        score = 0.88 if float(np.mean(batch)) > 0.0 else 0.12
        return np.array([[score]], dtype=np.float32)


def _make_image_bytes(fmt: str = "PNG", mode: str = "RGB", size: tuple[int, int] = (400, 320), color=(200, 200, 200)) -> bytes:
    img = Image.new(mode, size, color=color)
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def pneumonia_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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


def test_pneumonia_routes_require_auth():
    app = create_app()
    with TestClient(app) as client:
        r_page = client.get("/pneumonia", follow_redirects=False)
        assert r_page.status_code == 303
        assert r_page.headers["location"] == "/login"

        r_api = client.post(
            "/pneumonia/predict",
            files={"file": ("xray.png", _make_image_bytes(), "image/png")},
        )
        assert r_api.status_code == 401


def test_pneumonia_page_does_not_eager_load_model(pneumonia_client):
    client, app, _ = pneumonia_client
    svc: PneumoniaService = app.state.pneumonia_service
    assert svc.status == "unloaded"
    assert svc.model is None

    r_page = client.get("/pneumonia")
    assert r_page.status_code == 200
    assert "Pneumonia" in r_page.text
    assert svc.status == "unloaded"
    assert svc.model is None


def test_pneumonia_page_renders_required_javascript(pneumonia_client):
    client, _, _ = pneumonia_client
    r_page = client.get("/pneumonia")
    assert r_page.status_code == 200
    assert "/static/js/pneumonia.js" in r_page.text


def test_pneumonia_preprocessing_rgb_resize_and_normalization():
    svc = PneumoniaService(model_path=DEFAULT_MODEL_PATH, meta_path=DEFAULT_META_PATH)
    # Grayscale ('L') image with non-square dimensions
    gray_bytes = _make_image_bytes(fmt="PNG", mode="L", size=(512, 384), color=255)
    batch, resized = svc.validate_and_preprocess("chest.png", gray_bytes)

    assert resized.size == (299, 299)
    assert resized.mode == "RGB"
    assert batch.shape == (1, 299, 299, 3)
    assert batch.dtype == np.float32
    assert np.allclose(batch, 1.0, atol=1e-4)

    # Black JPEG image -> normalized to -1.0
    jpg_bytes = _make_image_bytes(fmt="JPEG", mode="RGB", size=(150, 150), color=(0, 0, 0))
    batch_zero, _ = svc.validate_and_preprocess("chest.jpg", jpg_bytes)
    assert batch_zero.shape == (1, 299, 299, 3)
    assert np.allclose(batch_zero, -1.0, atol=1e-4)


def test_pneumonia_invalid_and_corrupted_uploads_rejected(pneumonia_client, monkeypatch: pytest.MonkeyPatch):
    client, app, _ = pneumonia_client
    svc: PneumoniaService = app.state.pneumonia_service
    monkeypatch.setattr(svc, "_ensure_loaded", lambda: setattr(svc, "model", _DummyKerasModel()))

    # Unsupported extension
    r_txt = client.post("/pneumonia/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r_txt.status_code == 400
    assert "Unsupported image format" in r_txt.json()["detail"]

    # Spoofed .jpg with non-image content
    r_spoof = client.post("/pneumonia/predict", files={"file": ("fake.jpg", b"not an image", "image/jpeg")})
    assert r_spoof.status_code == 400

    # Empty file
    r_empty = client.post("/pneumonia/predict", files={"file": ("empty.png", b"", "image/png")})
    assert r_empty.status_code == 400
    assert "empty" in r_empty.json()["detail"].lower()

    # Corrupted PNG bytes
    r_corrupt = client.post("/pneumonia/predict", files={"file": ("bad.png", b"\x89PNG\r\n\x1a\ncorrupted", "image/png")})
    assert r_corrupt.status_code == 400


def test_pneumonia_lazy_load_once_with_thread_lock_and_session_persistence(
    pneumonia_client, monkeypatch: pytest.MonkeyPatch
):
    client, app, sessions_dir = pneumonia_client
    svc: PneumoniaService = app.state.pneumonia_service
    load_count = 0

    def _mock_ensure_loaded():
        nonlocal load_count
        if svc.status == "ready" and svc.model is not None:
            return
        with svc._lock:
            if svc.status == "ready" and svc.model is not None:
                return
            load_count += 1
            svc.model = _DummyKerasModel()
            svc.status = "ready"

    monkeypatch.setattr(svc, "_ensure_loaded", _mock_ensure_loaded)

    bright_png = _make_image_bytes(fmt="PNG", mode="RGB", size=(299, 299), color=(230, 230, 230))
    dark_jpg = _make_image_bytes(fmt="JPEG", mode="RGB", size=(299, 299), color=(20, 20, 20))

    def _call(img_bytes: bytes, name: str):
        return client.post(
            "/pneumonia/predict?include_gradcam=false",
            files={"file": (name, img_bytes, "image/png")},
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(_call, bright_png, "p1.png"),
            pool.submit(_call, dark_jpg, "p2.jpg"),
            pool.submit(_call, bright_png, "p3.png"),
        ]
        responses = [f.result() for f in futures]

    assert load_count == 1
    assert all(r.status_code == 200 for r in responses)

    body = responses[0].json()
    assert body["disease"] == "pneumonia"
    assert body["label"] in {"NORMAL", "PNEUMONIA"}
    assert abs((body["normal_probability"] + body["pneumonia_probability"]) - 1.0) < 1e-3
    assert "Medical Disclaimer" in body["disclaimer"]

    # Verify session persistence across reload
    r_reload = client.get("/pneumonia")
    assert r_reload.status_code == 200
    saved_files = list(sessions_dir.glob("*/disease_predictions.json"))
    assert len(saved_files) >= 1
    saved = json.loads(saved_files[0].read_text(encoding="utf-8"))
    assert "pneumonia" in saved
    assert saved["pneumonia"]["label"] in {"NORMAL", "PNEUMONIA"}


def test_pneumonia_real_model_if_tensorflow_installed(pneumonia_client):
    tf = pytest.importorskip("tensorflow")
    assert tf.__version__
    assert DEFAULT_MODEL_PATH.exists()

    client, app, _ = pneumonia_client
    img_bytes = _make_image_bytes(fmt="PNG", mode="L", size=(320, 320), color=128)
    resp = client.post(
        "/pneumonia/predict?include_gradcam=true",
        files={"file": ("synthetic_xray.png", img_bytes, "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["raw_class"] in {"0", "1"}
    assert data["label"] in {"NORMAL", "PNEUMONIA"}
    assert 0.0 <= data["normal_probability"] <= 1.0
    assert 0.0 <= data["pneumonia_probability"] <= 1.0
    assert abs((data["normal_probability"] + data["pneumonia_probability"]) - 1.0) < 1e-3
    assert app.state.pneumonia_service.status == "ready"
