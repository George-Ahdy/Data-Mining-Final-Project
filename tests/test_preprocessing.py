"""Phase 4 tests for Data Preprocessing pipeline builder, leakage prevention, and config persistence."""

import io
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.schemas.preprocessing import PreprocessingConfig
from app.services import preprocessing_service, session_store


@pytest.fixture()
def prep_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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


def _upload_csv(client: TestClient, csv_text: str, filename: str = "prep.csv") -> str:
    resp = client.post(
        "/api/data/upload",
        files={"file": (filename, io.BytesIO(csv_text.encode("utf-8")), "text/csv")},
    )
    assert resp.status_code == 200
    return resp.cookies["lab_session_id"]


def _make_imbalanced_csv(n_maj: int = 24, n_min: int = 6) -> str:
    lines = ["num1,num2,cat1,target"]
    for i in range(n_maj):
        val1 = "" if i == 0 else str(10 + i)
        cat = "" if i == 1 else ("A" if i % 2 == 0 else "B")
        lines.append(f"{val1},{100 + i},{cat},0")
    for j in range(n_min):
        lines.append(f"{50 + j},{200 + j},C,1")
    return "\n".join(lines) + "\n"


def test_preprocessing_routes_require_auth():
    """Preprocessing page and API endpoints must block unauthenticated requests."""
    app = create_app()
    with TestClient(app) as client:
        page_resp = client.get("/lab/preprocessing", follow_redirects=False)
        assert page_resp.status_code == 303
        assert page_resp.headers["location"] == "/login"

        assert client.get("/api/preprocessing/config").status_code == 401
        assert client.post("/api/preprocessing/preview", json={}).status_code == 401
        assert client.post("/api/preprocessing/save", json={}).status_code == 401


@pytest.mark.parametrize("num_imp", ["mean", "median", "constant"])
@pytest.mark.parametrize("cat_imp", ["most_frequent", "constant"])
def test_imputation_encoding_and_scaling(prep_client, num_imp: str, cat_imp: str):
    """Test numeric/categorical imputation, onehot/label encoding, and standard/minmax scaling."""
    client, _ = prep_client
    _upload_csv(client, _make_imbalanced_csv())

    cfg = {
        "target_column": "target",
        "numeric_imputer": num_imp,
        "numeric_constant": 0.0 if num_imp == "constant" else None,
        "categorical_imputer": cat_imp,
        "categorical_constant": "UNK" if cat_imp == "constant" else None,
        "encoding": "onehot" if cat_imp == "most_frequent" else "label",
        "scaler": "standard" if num_imp == "mean" else "minmax",
    }
    resp = client.post("/api/preprocessing/preview", json=cfg)
    assert resp.status_code == 200
    body = resp.json()
    assert body["train_rows_before_resample"] == 24
    assert body["test_rows"] == 6
    assert body["output_feature_count"] >= 3


@pytest.mark.parametrize(
    "selector",
    ["variance_threshold", "correlation_filter", "select_k_best", "model_importance"],
)
def test_feature_selection_methods(prep_client, selector: str):
    """Test all four feature selection methods."""
    client, _ = prep_client
    _upload_csv(client, _make_imbalanced_csv())

    resp = client.post(
        "/api/preprocessing/preview",
        json={
            "target_column": "target",
            "feature_selection": selector,
            "select_k": 2,
            "correlation_threshold": 0.9,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["output_feature_count"] >= 1


def test_feature_engineering_methods(prep_client):
    """Test log transform, binning, polynomial, and interaction features."""
    client, _ = prep_client
    _upload_csv(client, _make_imbalanced_csv())

    resp = client.post(
        "/api/preprocessing/preview",
        json={
            "target_column": "target",
            "log_transform_columns": ["num1"],
            "binning_columns": ["num2"],
            "polynomial_columns": ["num1"],
            "interaction_columns": ["num1", "num2"],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["output_feature_count"] > 3


@pytest.mark.parametrize(
    "method",
    ["class_weight", "smote", "random_oversample", "random_undersample"],
)
def test_imbalanced_handling_and_test_split_untouched(prep_client, method: str):
    """Verify imbalance handling resamples training split only and leaves test split untouched."""
    client, _ = prep_client
    _upload_csv(client, _make_imbalanced_csv(n_maj=25, n_min=5))

    resp = client.post(
        "/api/preprocessing/preview",
        json={
            "target_column": "target",
            "problem_type": "classification",
            "imbalance_method": method,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["test_rows"] == 6
    assert body["test_class_distribution"] == {"0": 5, "1": 1}

    if method == "class_weight":
        assert body["train_rows_before_resample"] == body["train_rows_after_resample"]
    elif method in {"smote", "random_oversample"}:
        assert body["train_rows_after_resample"] > body["train_rows_before_resample"]
        assert body["class_distribution_after"]["0"] == body["class_distribution_after"]["1"]
    else:
        assert body["train_rows_after_resample"] < body["train_rows_before_resample"]
        assert body["class_distribution_after"]["0"] == body["class_distribution_after"]["1"]


def test_invalid_preprocessing_configs_return_400(prep_client):
    """Reject incompatible column types, missing targets for supervised steps, and bad domains."""
    client, _ = prep_client
    _upload_csv(client, "num,neg,cat,target\n1,-5,a,0\n2,-2,b,0\n3,1,a,1\n4,2,b,1\n5,3,a,0\n6,4,b,1\n")

    bad_payloads = [
        {"feature_selection": "select_k_best"},  # no target
        {"imbalance_method": "smote"},  # no target
        {"target_column": "num", "problem_type": "regression", "imbalance_method": "smote"},
        {"target_column": "target", "log_transform_columns": ["cat"]},  # non-numeric
        {"target_column": "target", "log_transform_columns": ["neg"]},  # values <= -1
        {"target_column": "target", "interaction_columns": ["num"]},  # < 2 cols
        {"target_column": "unknown_col"},
    ]
    for payload in bad_payloads:
        resp = client.post("/api/preprocessing/preview", json=payload)
        assert resp.status_code == 400
        assert "detail" in resp.json()


def test_save_reload_session_isolation_and_original_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify saving/reloading config, session isolation, and original dataset preservation."""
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

            sid1 = _upload_csv(c1, _make_imbalanced_csv(), "one.csv")
            _upload_csv(c2, _make_imbalanced_csv(), "two.csv")

            orig_before, _ = session_store.load_original_dataset(sid1, base_dir=sessions_dir)
            work_before, _ = session_store.load_working_dataset(sid1, base_dir=sessions_dir)

            save_resp = c1.post(
                "/api/preprocessing/save",
                json={"target_column": "target", "scaler": "minmax", "imbalance_method": "smote"},
            )
            assert save_resp.status_code == 200

            reloaded_c1 = c1.get("/api/preprocessing/config").json()
            reloaded_c2 = c2.get("/api/preprocessing/config").json()
            assert reloaded_c1["scaler"] == "minmax"
            assert reloaded_c1["imbalance_method"] == "smote"
            assert reloaded_c2["scaler"] == "standard"
            assert reloaded_c2["target_column"] is None

            orig_after, _ = session_store.load_original_dataset(sid1, base_dir=sessions_dir)
            work_after, _ = session_store.load_working_dataset(sid1, base_dir=sessions_dir)
            pd.testing.assert_frame_equal(orig_after, orig_before)
            pd.testing.assert_frame_equal(work_after, work_before)
            assert c1.get("/lab/preprocessing").status_code == 200
    finally:
        if sessions_dir.exists():
            shutil.rmtree(sessions_dir, ignore_errors=True)


def test_no_data_leakage_from_test_split():
    """Verify imputer and scaler parameters are fitted ONLY on X_train, never influenced by X_test."""
    # Construct a dataset where one extreme value (10000.0) lands in X_test
    df = pd.DataFrame(
        {
            "x": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 10000.0],
            "y": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        }
    )
    cfg = PreprocessingConfig(
        target_column="y",
        test_size=0.2,
        random_state=42,
        numeric_imputer="mean",
        scaler="standard",
    )
    prepared = preprocessing_service.build_and_fit_pipeline(df, cfg)

    # Confirm 10000.0 is in X_test and NOT in X_train
    assert 10000.0 in prepared.X_test["x"].values
    assert 10000.0 not in prepared.X_train["x"].values

    # Fitted StandardScaler mean must equal X_train["x"].mean(), NOT full df["x"].mean()
    fitted_scaler = prepared.pipeline.named_steps["encode_scale"].named_transformers_["scale"]
    assert np.isclose(fitted_scaler.mean_[0], prepared.X_train["x"].mean())
    assert not np.isclose(fitted_scaler.mean_[0], df["x"].mean())
