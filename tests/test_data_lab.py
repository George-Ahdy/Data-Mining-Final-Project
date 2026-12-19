"""Phase 1 tests for Data Lab upload, Excel sheet selection, Parquet persistence, Explorer, and Dashboard."""

import io
from pathlib import Path
import shutil

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.services import session_store


@pytest.fixture()
def auth_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an authenticated TestClient with isolated session storage."""
    monkeypatch.setattr(session_store, "DATA_ROOT", tmp_path / "sessions")
    app = create_app()
    with TestClient(app) as client:
        settings = get_settings()
        client.post(
            "/auth/login",
            data={"username": settings.ADMIN_USERNAME, "password": settings.ADMIN_PASSWORD},
            follow_redirects=False,
        )
        yield client, tmp_path / "sessions"
    if (tmp_path / "sessions").exists():
        shutil.rmtree(tmp_path / "sessions", ignore_errors=True)


def test_data_lab_routes_require_auth():
    """Data Lab pages and API routes must block unauthenticated requests."""
    app = create_app()
    with TestClient(app) as client:
        for page in ["/lab", "/lab/explorer", "/lab/dashboard"]:
            resp = client.get(page, follow_redirects=False)
            assert resp.status_code == 303
            assert resp.headers["location"] == "/login"

        for api_path in ["/api/data/summary", "/api/data/dashboard"]:
            resp = client.get(api_path, follow_redirects=False)
            assert resp.status_code == 401


def test_messy_csv_upload_explorer_and_dashboard(auth_client):
    """Upload a messy CSV (spaces in headers, mixed types, missing, duplicates) and verify Explorer + Dashboard."""
    client, sessions_dir = auth_client
    csv_content = (
        "Patient Age,  Mixed Code  ,City\n"
        "30,101,Cairo\n"
        "30,101,Cairo\n"
        ",abc,Alexandria\n"
        "45,202,\n"
    ).encode("utf-8")

    upload_resp = client.post(
        "/api/data/upload",
        files={"file": ("messy patients.csv", io.BytesIO(csv_content), "text/csv")},
    )
    assert upload_resp.status_code == 200
    payload = upload_resp.json()
    assert payload["rows"] == 4
    assert payload["columns"] == 3
    assert "lab_session_id" in upload_resp.cookies

    session_id = upload_resp.cookies["lab_session_id"]
    assert (sessions_dir / session_id / "original.parquet").exists()
    assert (sessions_dir / session_id / "working.parquet").exists()

    summary_resp = client.get("/api/data/summary?n=2")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["rows"] == 4
    assert summary["columns"] == 3
    assert "Patient Age" in summary["numeric_columns"]
    assert "  Mixed Code  " in summary["categorical_columns"]
    assert summary["duplicate_rows"] == 1
    assert summary["total_missing"] == 2
    assert len(summary["head_rows"]) == 2
    assert len(summary["tail_rows"]) == 2
    assert "Patient Age" in summary["describe_numeric"]
    assert "City" in summary["describe_categorical"]

    dash_resp = client.get("/api/data/dashboard")
    assert dash_resp.status_code == 200
    dash = dash_resp.json()
    assert dash["kpis"]["rows"] == 4
    assert dash["kpis"]["columns"] == 3
    assert dash["kpis"]["duplicate_rows"] == 1
    assert dash["kpis"]["numeric_count"] == 1
    assert dash["kpis"]["categorical_count"] == 2
    assert "data" in dash["missing_chart"]
    assert "layout" in dash["missing_chart"]
    assert "data" in dash["dtype_chart"]

    explorer_page = client.get("/lab/explorer")
    assert explorer_page.status_code == 200
    assert "messy patients.csv" in explorer_page.text

    dashboard_page = client.get("/lab/dashboard")
    assert dashboard_page.status_code == 200
    assert "Missing Values per Column" in dashboard_page.text or "missingChart" in dashboard_page.text


def test_excel_sheet_inspection_and_selection(auth_client):
    """Upload a multi-sheet .xlsx workbook, inspect sheets, and select a non-default sheet."""
    client, _ = auth_client
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"a": [1, 2]}).to_excel(writer, sheet_name="First", index=False)
        pd.DataFrame({"x": [10, 20, 30], "y": ["u", "v", "w"]}).to_excel(
            writer, sheet_name="Second", index=False
        )
    xlsx_bytes = buf.getvalue()

    sheets_resp = client.post(
        "/api/data/sheets",
        files={"file": ("multi.xlsx", io.BytesIO(xlsx_bytes), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert sheets_resp.status_code == 200
    assert sheets_resp.json()["sheets"] == ["First", "Second"]

    bad_sheet_resp = client.post(
        "/api/data/upload",
        files={"file": ("multi.xlsx", io.BytesIO(xlsx_bytes), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        data={"sheet_name": "MissingSheet"},
    )
    assert bad_sheet_resp.status_code == 400

    upload_resp = client.post(
        "/api/data/upload",
        files={"file": ("multi.xlsx", io.BytesIO(xlsx_bytes), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        data={"sheet_name": "Second"},
    )
    assert upload_resp.status_code == 200
    assert upload_resp.json()["sheet_name"] == "Second"
    assert upload_resp.json()["rows"] == 3
    assert upload_resp.json()["columns"] == 2


def test_upload_validation_failures(auth_client, monkeypatch: pytest.MonkeyPatch):
    """Reject unsupported extensions, empty files, spoofed content, and oversized uploads."""
    client, _ = auth_client

    # No dataset yet -> 404
    assert client.get("/api/data/summary").status_code == 404

    # Unsupported extension
    resp_ext = client.post(
        "/api/data/upload",
        files={"file": ("notes.txt", io.BytesIO(b"hello,world"), "text/plain")},
    )
    assert resp_ext.status_code == 400

    # Empty file
    resp_empty = client.post(
        "/api/data/upload",
        files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")},
    )
    assert resp_empty.status_code == 400

    # Binary content disguised as .csv
    resp_spoof_csv = client.post(
        "/api/data/upload",
        files={"file": ("fake.csv", io.BytesIO(b"PK\x03\x04\x00binary"), "text/csv")},
    )
    assert resp_spoof_csv.status_code == 400

    # Plain text disguised as .xlsx
    resp_spoof_xlsx = client.post(
        "/api/data/upload",
        files={"file": ("fake.xlsx", io.BytesIO(b"not really an excel file"), "application/octet-stream")},
    )
    assert resp_spoof_xlsx.status_code == 400

    # Oversized file
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    get_settings.cache_clear()
    try:
        oversized = b"a,b\n" + (b"1,2\n" * 300_000)  # > 1 MB
        resp_big = client.post(
            "/api/data/upload",
            files={"file": ("big.csv", io.BytesIO(oversized), "text/csv")},
        )
        assert resp_big.status_code == 413
    finally:
        get_settings.cache_clear()
