"""Phase 2 tests for Data Cleaning operations, validation, history, reset, and auth."""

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
def cleaning_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an authenticated TestClient with isolated session storage and a sample dataset."""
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


def _upload_csv(client: TestClient, csv_text: str, filename: str = "sample.csv") -> str:
    resp = client.post(
        "/api/data/upload",
        files={"file": (filename, io.BytesIO(csv_text.encode("utf-8")), "text/csv")},
    )
    assert resp.status_code == 200
    return resp.cookies["lab_session_id"]


def test_cleaning_routes_require_auth():
    """Cleaning HTML page and API routes must block unauthenticated requests."""
    app = create_app()
    with TestClient(app) as client:
        page_resp = client.get("/lab/cleaning", follow_redirects=False)
        assert page_resp.status_code == 303
        assert page_resp.headers["location"] == "/login"

        assert client.get("/api/cleaning/state").status_code == 401
        for endpoint in [
            "/api/cleaning/missing",
            "/api/cleaning/duplicates",
            "/api/cleaning/dtype",
            "/api/cleaning/outliers",
            "/api/cleaning/categorical",
            "/api/cleaning/reset",
        ]:
            assert client.post(endpoint, json={}).status_code == 401


def test_missing_value_strategies_and_validation(cleaning_client):
    """Test all 7 missing-value strategies and verify invalid operations fail cleanly."""
    client, sessions_dir = cleaning_client
    csv_data = (
        "num_a,num_b,cat_c,all_na\n"
        "10,1.0,Yes,\n"
        ",2.0,No,\n"
        "30,,Yes,\n"
        "40,4.0,,\n"
    )
    sid = _upload_csv(client, csv_data)

    # Invalid: mean on categorical column -> 400 and no log entry
    bad_mean = client.post(
        "/api/cleaning/missing",
        json={"column": "cat_c", "strategy": "mean"},
    )
    assert bad_mean.status_code == 400
    assert len(session_store.load_cleaning_log(sid, base_dir=sessions_dir)) == 0

    # Invalid: median on all-NaN column -> 400
    bad_all_na = client.post(
        "/api/cleaning/missing",
        json={"column": "all_na", "strategy": "mode"},
    )
    assert bad_all_na.status_code == 400

    # Mean imputation on num_a
    r1 = client.post("/api/cleaning/missing", json={"column": "num_a", "strategy": "mean"})
    assert r1.status_code == 200
    assert r1.json()["affected_count"] == 1

    # Median imputation on num_b
    r2 = client.post("/api/cleaning/missing", json={"column": "num_b", "strategy": "median"})
    assert r2.status_code == 200
    assert r2.json()["affected_count"] == 1

    # Mode imputation on cat_c
    r3 = client.post("/api/cleaning/missing", json={"column": "cat_c", "strategy": "mode"})
    assert r3.status_code == 200
    assert r3.json()["affected_count"] == 1

    # Drop all_na column
    r4 = client.post("/api/cleaning/missing", json={"column": "all_na", "strategy": "drop_columns"})
    assert r4.status_code == 200

    # Test constant, ffill, drop_rows on a fresh upload
    _upload_csv(client, "x,y\n1,a\n,\n3,b\n")
    r5 = client.post("/api/cleaning/missing", json={"column": "y", "strategy": "ffill"})
    assert r5.status_code == 200
    assert r5.json()["affected_count"] == 1

    r6 = client.post(
        "/api/cleaning/missing",
        json={"column": "x", "strategy": "constant", "constant_value": "99"},
    )
    assert r6.status_code == 200
    assert r6.json()["affected_count"] == 1

    _upload_csv(client, "x,y\n1,a\n,b\n")
    r7 = client.post("/api/cleaning/missing", json={"column": "x", "strategy": "drop_rows"})
    assert r7.status_code == 200
    assert r7.json()["rows_before"] == 2
    assert r7.json()["rows_after"] == 1


def test_duplicate_detection_and_removal(cleaning_client):
    """Verify duplicate count/preview and user-triggered removal."""
    client, _ = cleaning_client
    _upload_csv(client, "id,val\n1,a\n1,a\n2,b\n")

    state = client.get("/api/cleaning/state").json()
    assert state["duplicate_count"] == 1
    assert len(state["duplicate_preview"]) == 2

    rem = client.post("/api/cleaning/duplicates", json={"keep": "first"})
    assert rem.status_code == 200
    body = rem.json()
    assert body["rows_before"] == 3
    assert body["rows_after"] == 2
    assert body["affected_count"] == 1


def test_dtype_conversions_and_failures(cleaning_client):
    """Test numeric, category, datetime, string conversions and explicit failure handling."""
    client, sessions_dir = cleaning_client
    sid = _upload_csv(
        client,
        "num_str,bad_num,dt_str,cat_str\n"
        "10,10,2026-01-01,red\n"
        "20,oops,2026-01-02,blue\n",
    )

    # Failed conversion (default on_error='fail') leaves working DataFrame unchanged
    bad = client.post(
        "/api/cleaning/dtype",
        json={"column": "bad_num", "target_dtype": "numeric", "on_error": "fail"},
    )
    assert bad.status_code == 400
    assert "1 failed" in bad.json()["detail"]
    df_after_fail, _ = session_store.load_working_dataset(sid, base_dir=sessions_dir)
    assert df_after_fail["bad_num"].tolist() == ["10", "oops"]

    # Coerce mode converts valid and marks invalid as missing with counts reported
    coerced = client.post(
        "/api/cleaning/dtype",
        json={"column": "bad_num", "target_dtype": "numeric", "on_error": "coerce"},
    )
    assert coerced.status_code == 200
    assert coerced.json()["details"]["converted_count"] == 1
    assert coerced.json()["details"]["failed_count"] == 1

    # Valid conversions
    assert client.post("/api/cleaning/dtype", json={"column": "num_str", "target_dtype": "numeric"}).status_code == 200
    assert client.post("/api/cleaning/dtype", json={"column": "dt_str", "target_dtype": "datetime"}).status_code == 200
    assert client.post("/api/cleaning/dtype", json={"column": "cat_str", "target_dtype": "category"}).status_code == 200
    str_res = client.post("/api/cleaning/dtype", json={"column": "num_str", "target_dtype": "string"})
    assert str_res.status_code == 200

    df_final, _ = session_store.load_working_dataset(sid, base_dir=sessions_dir)
    assert list(df_final.columns) == ["num_str", "bad_num", "dt_str", "cat_str"]


def test_outliers_iqr_zscore_and_edge_cases(cleaning_client):
    """Test IQR and Z-score detection with report, remove, cap, and edge cases."""
    client, _ = cleaning_client
    _upload_csv(
        client,
        "score,const_col,label\n"
        "10,5,a\n11,5,b\n12,5,c\n10,5,d\n11,5,e\n1000,5,f\n,5,g\n",
    )

    # Non-numeric rejected
    assert client.post(
        "/api/cleaning/outliers",
        json={"column": "label", "method": "iqr", "action": "report"},
    ).status_code == 400

    # Constant column -> 0 outliers, no division by zero
    const_res = client.post(
        "/api/cleaning/outliers",
        json={"column": "const_col", "method": "zscore", "action": "report"},
    )
    assert const_res.status_code == 200
    assert const_res.json()["outliers_detected"] == 0

    # IQR report
    rep = client.post(
        "/api/cleaning/outliers",
        json={"column": "score", "method": "iqr", "action": "report", "threshold": 1.5},
    )
    assert rep.status_code == 200
    assert rep.json()["outliers_detected"] == 1
    assert rep.json()["rows_before"] == rep.json()["rows_after"]

    # Z-score cap
    cap = client.post(
        "/api/cleaning/outliers",
        json={"column": "score", "method": "zscore", "action": "cap", "threshold": 2.0},
    )
    assert cap.status_code == 200
    assert cap.json()["outliers_detected"] == 1
    assert cap.json()["affected_count"] == 1

    # IQR remove on fresh upload
    _upload_csv(client, "v\n10\n11\n12\n10\n11\n500\n")
    rem = client.post(
        "/api/cleaning/outliers",
        json={"column": "v", "method": "iqr", "action": "remove", "threshold": 1.5},
    )
    assert rem.status_code == 200
    assert rem.json()["rows_before"] == 6
    assert rem.json()["rows_after"] == 5


def test_categorical_cleaning_and_unrelated_columns_untouched(cleaning_client):
    """Test trim, lowercase, mapping, and merging on a single column without affecting others."""
    client, sessions_dir = cleaning_client
    sid = _upload_csv(
        client,
        "answer,other\n"
        "yes,KEEP_ME\n"
        "Yes , KEEP \n"
        "YES,other\n"
        "yeah,end\n",
    )

    res = client.post(
        "/api/cleaning/categorical",
        json={
            "column": "answer",
            "trim_whitespace": True,
            "lowercase": True,
            "merge_values": ["yeah"],
            "merge_into": "yes",
        },
    )
    assert res.status_code == 200
    assert res.json()["details"]["unique_before"] == 4
    assert res.json()["details"]["unique_after"] == 1

    df_now, _ = session_store.load_working_dataset(sid, base_dir=sessions_dir)
    assert df_now["answer"].tolist() == ["yes", "yes", "yes", "yes"]
    assert df_now["other"].tolist() == ["KEEP_ME", " KEEP ", "other", "end"]


def test_reset_and_history_persistence_and_session_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify cleaning log persists across requests, reset restores original, and sessions are isolated."""
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr(session_store, "DATA_ROOT", sessions_dir)
    settings = get_settings()
    app = create_app()

    try:
        with TestClient(app) as client_a, TestClient(app) as client_b:
            for c in (client_a, client_b):
                c.post(
                    "/auth/login",
                    data={"username": settings.ADMIN_USERNAME, "password": settings.ADMIN_PASSWORD},
                    follow_redirects=False,
                )

            sid_a = _upload_csv(client_a, "x\n1\n1\n2\n", "a.csv")
            sid_b = _upload_csv(client_b, "y\n10\n20\n", "b.csv")

            assert client_a.post("/api/cleaning/duplicates", json={"keep": "first"}).status_code == 200

            # History persists on reload / state fetch for session A, empty for session B
            state_a = client_a.get("/api/cleaning/state").json()
            state_b = client_b.get("/api/cleaning/state").json()
            assert len(state_a["history"]) == 1
            assert state_a["rows"] == 2
            assert len(state_b["history"]) == 0
            assert state_b["rows"] == 2

            # Original in session A still has 3 rows
            orig_a, _ = session_store.load_original_dataset(sid_a, base_dir=sessions_dir)
            assert len(orig_a) == 3

            # Reset session A restores 3 rows and preserves audit history by appending a reset event
            reset_resp = client_a.post("/api/cleaning/reset")
            assert reset_resp.status_code == 200
            assert reset_resp.json()["rows_after"] == 3
            assert "timestamp" in reset_resp.json()
            assert "reverted" in reset_resp.json()["message"].lower()

            state_a_after = client_a.get("/api/cleaning/state").json()
            assert state_a_after["rows"] == 3
            assert len(state_a_after["history"]) == 2
            assert state_a_after["history"][0]["operation"] == "remove_duplicates"
            assert state_a_after["history"][1]["operation"] == "reset"
            assert state_a_after["history"][1]["details"]["reverted_to_original"] is True
            assert (sessions_dir / sid_a / "original.parquet").exists()
            assert (sessions_dir / sid_b / "original.parquet").exists()

            # Uploading a new dataset in session A starts a fresh cleaning history
            _upload_csv(client_a, "z\n100\n", "fresh.csv")
            state_a_fresh = client_a.get("/api/cleaning/state").json()
            assert state_a_fresh["filename"] == "fresh.csv"
            assert state_a_fresh["history"] == []

            # Cleaning page renders 200
            assert client_a.get("/lab/cleaning").status_code == 200
    finally:
        if sessions_dir.exists():
            shutil.rmtree(sessions_dir, ignore_errors=True)


def test_sequential_cleaning_operations_and_reset(cleaning_client):
    """Run missing -> duplicates -> dtype -> outliers -> categorical sequentially, then reset."""
    client, sessions_dir = cleaning_client
    csv_data = (
        "age,score_str,status\n"
        "20,10,Yes \n"
        "20,10,Yes \n"
        ",12,YES\n"
        "30,11,yes\n"
        "40,500,no\n"
    )
    sid = _upload_csv(client, csv_data)

    # 1. Handle missing values (mean on age)
    r1 = client.post("/api/cleaning/missing", json={"column": "age", "strategy": "mean"})
    assert r1.status_code == 200
    df1, _ = session_store.load_working_dataset(sid, base_dir=sessions_dir)
    assert int(df1["age"].isna().sum()) == 0
    assert len(client.get("/api/cleaning/state").json()["history"]) == 1

    # 2. Remove duplicates
    r2 = client.post("/api/cleaning/duplicates", json={"keep": "first"})
    assert r2.status_code == 200
    df2, _ = session_store.load_working_dataset(sid, base_dir=sessions_dir)
    assert len(df2) == 4
    assert len(client.get("/api/cleaning/state").json()["history"]) == 2

    # 3. Convert score_str to numeric
    r3 = client.post(
        "/api/cleaning/dtype",
        json={"column": "score_str", "target_dtype": "numeric", "on_error": "fail"},
    )
    assert r3.status_code == 200
    df3, _ = session_store.load_working_dataset(sid, base_dir=sessions_dir)
    assert pd.api.types.is_numeric_dtype(df3["score_str"])
    assert len(client.get("/api/cleaning/state").json()["history"]) == 3

    # 4. Detect and cap outliers in score_str
    r4 = client.post(
        "/api/cleaning/outliers",
        json={"column": "score_str", "method": "iqr", "action": "cap", "threshold": 1.5},
    )
    assert r4.status_code == 200
    assert r4.json()["outliers_detected"] == 1
    df4, _ = session_store.load_working_dataset(sid, base_dir=sessions_dir)
    assert float(df4["score_str"].max()) < 500.0
    assert len(client.get("/api/cleaning/state").json()["history"]) == 4

    # 5. Normalize categorical values in status
    r5 = client.post(
        "/api/cleaning/categorical",
        json={"column": "status", "trim_whitespace": True, "lowercase": True},
    )
    assert r5.status_code == 200
    df5, _ = session_store.load_working_dataset(sid, base_dir=sessions_dir)
    assert sorted(df5["status"].unique().tolist()) == ["no", "yes"]
    assert len(client.get("/api/cleaning/state").json()["history"]) == 5

    # 6. Reset and verify original dataset is restored while 6-entry audit log is preserved
    reset_resp = client.post("/api/cleaning/reset")
    assert reset_resp.status_code == 200
    df_reset, _ = session_store.load_working_dataset(sid, base_dir=sessions_dir)
    df_orig, _ = session_store.load_original_dataset(sid, base_dir=sessions_dir)
    pd.testing.assert_frame_equal(df_reset, df_orig)
    history = client.get("/api/cleaning/state").json()["history"]
    assert len(history) == 6
    assert history[-1]["operation"] == "reset"


def test_original_dataset_integrity_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Snapshot original dataset with empty/duplicate column names and verify it never changes."""
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr(session_store, "DATA_ROOT", sessions_dir)
    settings = get_settings()
    app = create_app()

    try:
        with TestClient(app) as client:
            client.post(
                "/auth/login",
                data={"username": settings.ADMIN_USERNAME, "password": settings.ADMIN_PASSWORD},
                follow_redirects=False,
            )

            # Build an Excel workbook with duplicate and empty column names + mixed types
            df_input = pd.DataFrame(
                [[10, "a", 1.5], [10, "a", 1.5], [20, "b", None]],
                columns=["score", "score", ""],
            )
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                df_input.to_excel(writer, sheet_name="Sheet1", index=False)

            # Bypass pandas auto-mangling by saving directly via session_store as initial upload
            sid = session_store.create_session_id()
            session_store.save_initial_dataset(
                session_id=sid,
                df=df_input,
                filename="integrity.xlsx",
                sheet_name="Sheet1",
                base_dir=sessions_dir,
            )
            client.cookies.set("lab_session_id", sid)

            orig_snapshot, _ = session_store.load_original_dataset(sid, base_dir=sessions_dir)
            orig_cols_snapshot = list(orig_snapshot.columns)
            orig_dtypes_snapshot = [str(dt) for dt in orig_snapshot.dtypes]

            # Perform mutating and failing cleaning operations
            client.post("/api/cleaning/duplicates", json={"keep": "first"})
            client.post("/api/cleaning/missing", json={"column": "", "strategy": "mean"})
            client.post("/api/cleaning/dtype", json={"column": "", "target_dtype": "datetime", "on_error": "fail"})

            orig_after, _ = session_store.load_original_dataset(sid, base_dir=sessions_dir)
            assert list(orig_after.columns) == orig_cols_snapshot
            assert [str(dt) for dt in orig_after.dtypes] == orig_dtypes_snapshot
            pd.testing.assert_frame_equal(orig_after, orig_snapshot)
    finally:
        if sessions_dir.exists():
            shutil.rmtree(sessions_dir, ignore_errors=True)


def test_failed_operation_atomicity(cleaning_client):
    """Failed cleaning operations must not alter working DataFrame or append history."""
    client, sessions_dir = cleaning_client
    sid = _upload_csv(client, "num,txt\n1,hello\n2,world\n")
    working_before, _ = session_store.load_working_dataset(sid, base_dir=sessions_dir)
    history_before = session_store.load_cleaning_log(sid, base_dir=sessions_dir)

    failures = [
        ("/api/cleaning/missing", {"column": "txt", "strategy": "mean"}),
        ("/api/cleaning/missing", {"column": "missing_col", "strategy": "drop_rows"}),
        ("/api/cleaning/dtype", {"column": "txt", "target_dtype": "numeric", "on_error": "fail"}),
        ("/api/cleaning/outliers", {"column": "txt", "method": "iqr", "action": "remove"}),
        ("/api/cleaning/categorical", {"column": "txt", "trim_whitespace": False, "lowercase": False}),
    ]
    for endpoint, payload in failures:
        resp = client.post(endpoint, json=payload)
        assert resp.status_code == 400
        assert "detail" in resp.json()

    working_after, _ = session_store.load_working_dataset(sid, base_dir=sessions_dir)
    history_after = session_store.load_cleaning_log(sid, base_dir=sessions_dir)
    pd.testing.assert_frame_equal(working_after, working_before)
    assert history_after == history_before
