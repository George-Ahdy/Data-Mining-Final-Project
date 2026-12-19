"""Phase 6 tests for Export & Download endpoints, HTML report escaping, and session isolation."""

import io
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification

from app.core.config import get_settings
from app.main import create_app
from app.services import session_store


@pytest.fixture()
def export_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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


def _upload_csv(client: TestClient, csv_text: str, filename: str = "data.csv") -> str:
    resp = client.post(
        "/api/data/upload",
        files={"file": (filename, io.BytesIO(csv_text.encode("utf-8")), "text/csv")},
    )
    assert resp.status_code == 200
    return resp.cookies["lab_session_id"]


def test_export_routes_require_auth():
    """All export pages and endpoints must block unauthenticated requests."""
    app = create_app()
    with TestClient(app) as client:
        page = client.get("/lab/export", follow_redirects=False)
        assert page.status_code == 303
        assert page.headers["location"] == "/login"

        for ep in [
            "/api/export/dataset/csv",
            "/api/export/dataset/excel",
            "/api/export/analysis/csv",
            "/api/export/analysis/excel",
            "/api/export/ml/json",
            "/api/export/ml/csv",
            "/api/export/report/html",
        ]:
            assert client.get(ep).status_code == 401


def test_cleaned_dataset_and_analysis_exports(export_client):
    """Exporting dataset CSV/Excel must reflect working copy after cleaning, not original."""
    client, _ = export_client
    _upload_csv(
        client,
        "age,city\n20,Cairo\n20,Cairo\n30,Alex\n",
        filename="patients.csv",
    )
    # Remove duplicate row from working copy (original has 3 rows, working now has 2)
    assert client.post("/api/cleaning/duplicates", json={"keep": "first"}).status_code == 200

    csv_resp = client.get("/api/export/dataset/csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    df_csv = pd.read_csv(io.StringIO(csv_resp.text))
    assert len(df_csv) == 2
    assert list(df_csv.columns) == ["age", "city"]

    xlsx_resp = client.get("/api/export/dataset/excel")
    assert xlsx_resp.status_code == 200
    df_xlsx = pd.read_excel(io.BytesIO(xlsx_resp.content), engine="openpyxl")
    assert len(df_xlsx) == 2
    assert list(df_xlsx.columns) == ["age", "city"]

    # Analysis exports
    ana_csv = client.get("/api/export/analysis/csv")
    assert ana_csv.status_code == 200
    assert "Numeric Descriptive Statistics" in ana_csv.text
    assert "Categorical Descriptive Statistics" in ana_csv.text

    ana_xlsx = client.get("/api/export/analysis/excel")
    assert ana_xlsx.status_code == 200
    xl = pd.ExcelFile(io.BytesIO(ana_xlsx.content), engine="openpyxl")
    assert "Numeric_Summary" in xl.sheet_names
    assert "Categorical_Summary" in xl.sheet_names

    assert client.get("/lab/export").status_code == 200


def test_ml_results_export_chart_export_and_html_report_escaping(export_client):
    """Verify ML JSON/CSV exports, chart export, and XSS-escaped HTML report."""
    client, _ = export_client
    X, y = make_classification(n_samples=40, n_features=3, n_informative=2, n_redundant=0, random_state=42)
    df = pd.DataFrame(X, columns=["f1", "f2", "f3"])
    df["<script>alert(1)</script>"] = np.where(df["f1"] > 0, "<b>A</b>", "B")
    df["target"] = y

    _upload_csv(client, df.to_csv(index=False), filename="xss_<script>bad</script>.csv")
    client.post("/api/cleaning/categorical", json={"column": "<script>alert(1)</script>", "trim_whitespace": True})
    client.post("/api/preprocessing/save", json={"target_column": "target", "scaler": "standard"})

    train_resp = client.post(
        "/api/ml/train",
        json={
            "problem_type": "classification",
            "target_column": "target",
            "feature_columns": ["f1", "f2", "f3"],
            "models": ["logistic_regression", "random_forest"],
            "cv_folds": 3,
            "comparison_metric": "f1",
        },
    )
    assert train_resp.status_code == 200

    ml_json = client.get("/api/export/ml/json")
    assert ml_json.status_code == 200
    parsed = json.loads(ml_json.text)
    assert parsed["comparison_metric"] == "f1"
    assert len(parsed["results"]) == 2
    assert parsed["best_model_name"] is not None

    ml_csv = client.get("/api/export/ml/csv")
    assert ml_csv.status_code == 200
    df_ml = pd.read_csv(io.StringIO(ml_csv.text))
    assert len(df_ml) == 2
    assert set(["model_name", "category", "is_best", "f1"]).issubset(df_ml.columns)

    # Chart export (reusing Phase 3 viz endpoints)
    chart_resp = client.post("/api/viz/chart", json={"chart_type": "histogram", "x_column": "f1"})
    assert chart_resp.status_code == 200
    html_chart = client.post(
        "/api/viz/export-html",
        json={"figure": chart_resp.json()["figure"], "title": "f1_hist"},
    )
    assert html_chart.status_code == 200
    assert "plotly" in html_chart.text.lower()

    # HTML analysis report + escaping check
    report_resp = client.get("/api/export/report/html")
    assert report_resp.status_code == 200
    html_body = report_resp.text
    assert "Dataset Summary" in html_body
    assert "Cleaning History" in html_body
    assert "EDA Highlights" in html_body
    assert "Preprocessing Configuration" in html_body
    assert "ML Model Comparison" in html_body
    assert "Conclusion" in html_body
    assert "<script>alert(1)</script>" not in html_body
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_body
    assert "<script>bad</script>" not in html_body


def test_missing_data_edge_cases_and_session_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify 404 on missing dataset/models, session isolation, and path traversal rejection."""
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

            # No dataset uploaded yet -> 404
            assert c1.get("/api/export/dataset/csv").status_code == 404
            assert c1.get("/api/export/report/html").status_code == 404

            # Upload in session 1 only, no ML trained yet -> ML export returns 404
            _upload_csv(c1, "x,y\n1,2\n3,4\n", "s1.csv")
            assert c1.get("/api/export/ml/json").status_code == 404
            assert c1.get("/api/export/ml/csv").status_code == 404

            # Upload different dataset in session 2 -> exports are isolated
            _upload_csv(c2, "z\n99\n", "s2.csv")
            s1_csv = c1.get("/api/export/dataset/csv").text
            s2_csv = c2.get("/api/export/dataset/csv").text
            assert "x,y" in s1_csv and "z" not in s1_csv
            assert "z" in s2_csv and "x,y" not in s2_csv

            # Path traversal in lab_session_id cookie -> 404
            c1.cookies.set("lab_session_id", "../../etc/passwd")
            assert c1.get("/api/export/dataset/csv").status_code == 404
            assert c1.get("/api/export/report/html").status_code == 404
    finally:
        if sessions_dir.exists():
            shutil.rmtree(sessions_dir, ignore_errors=True)
