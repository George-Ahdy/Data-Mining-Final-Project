"""Focused tests for lossless Parquet preservation, session isolation, and original/working copies."""

from datetime import datetime
import io
from pathlib import Path
import shutil

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.services import session_store


def test_lossless_mixed_types_and_column_names(tmp_path: Path):
    """Original dataset must preserve mixed Python types and empty/duplicate column names."""
    base_dir = tmp_path / "sessions"
    sid = session_store.create_session_id()

    df = pd.DataFrame(
        [
            [10, 1.5, True, datetime(2026, 1, 1, 12, 0), 100],
            ["abc", 2.5, False, datetime(2026, 1, 2, 12, 0), 200],
            [True, 3.5, True, datetime(2026, 1, 3, 12, 0), 300],
            [3.25, 4.5, False, datetime(2026, 1, 4, 12, 0), 400],
            [None, None, True, None, 500],
        ],
        columns=["mixed_col", "float_col", "bool_col", "dt_col", "mixed_col"],
    )
    # Also include an empty column name
    df.columns = ["mixed_col", "float_col", "bool_col", "", "mixed_col"]

    session_store.save_initial_dataset(
        session_id=sid,
        df=df,
        filename="lossless.xlsx",
        sheet_name="Sheet1",
        base_dir=base_dir,
    )

    loaded_orig, meta = session_store.load_original_dataset(sid, base_dir=base_dir)
    assert meta["filename"] == "lossless.xlsx"
    assert list(loaded_orig.columns) == ["mixed_col", "float_col", "bool_col", "", "mixed_col"]

    mixed_vals = loaded_orig.iloc[:, 0].tolist()
    assert mixed_vals[0] == 10 and type(mixed_vals[0]) is int
    assert mixed_vals[1] == "abc" and type(mixed_vals[1]) is str
    assert mixed_vals[2] is True and type(mixed_vals[2]) is bool
    assert mixed_vals[3] == 3.25 and type(mixed_vals[3]) is float
    assert pd.isna(mixed_vals[4])

    assert pd.api.types.is_float_dtype(loaded_orig["float_col"])
    assert pd.api.types.is_bool_dtype(loaded_orig["bool_col"])
    assert pd.api.types.is_datetime64_any_dtype(loaded_orig.iloc[:, 3])


def test_original_and_working_copies_are_independent(tmp_path: Path):
    """Modifying working copy must not affect original, and reset restores original."""
    base_dir = tmp_path / "sessions"
    sid = session_store.create_session_id()

    orig_df = pd.DataFrame({"age": [20, 30, 40], "mixed": [1, "two", True]})
    session_store.save_initial_dataset(sid, orig_df, filename="test.csv", base_dir=base_dir)

    modified_df = pd.DataFrame({"age": [99], "mixed": ["changed"]})
    session_store.save_working_dataset(sid, modified_df, base_dir=base_dir)

    working_now, _ = session_store.load_working_dataset(sid, base_dir=base_dir)
    original_now, _ = session_store.load_original_dataset(sid, base_dir=base_dir)

    assert len(working_now) == 1
    assert working_now.iloc[0]["age"] == 99
    assert len(original_now) == 3
    assert original_now["age"].tolist() == [20, 30, 40]
    assert original_now["mixed"].tolist() == [1, "two", True]

    restored = session_store.reset_working_dataset(sid, base_dir=base_dir)
    working_after_reset, _ = session_store.load_working_dataset(sid, base_dir=base_dir)
    assert len(restored) == 3
    assert working_after_reset["age"].tolist() == [20, 30, 40]
    assert working_after_reset["mixed"].tolist() == [1, "two", True]


@pytest.mark.parametrize(
    "bad_sid",
    [
        None,
        "",
        "not-a-uuid",
        "../../etc/passwd",
        "../other-session",
        "..\\..\\secret",
        "12345678-1234-1234-1234-123456789012",  # not UUID4 version bits
    ],
)
def test_invalid_and_traversal_session_ids_rejected(tmp_path: Path, bad_sid: str | None):
    """Invalid session IDs and path traversal strings must be rejected safely."""
    base_dir = tmp_path / "sessions"
    assert session_store.is_valid_session_id(bad_sid) is False
    assert session_store.has_dataset(bad_sid, base_dir=base_dir) is False
    with pytest.raises(session_store.SessionStoreError):
        session_store.load_working_dataset(bad_sid or "", base_dir=base_dir)


def test_two_sessions_are_isolated_via_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Two independent authenticated sessions cannot access or overwrite each other's datasets."""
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

            resp_a = client_a.post(
                "/api/data/upload",
                files={"file": ("alpha.csv", io.BytesIO(b"col_a\n1\n2\n"), "text/csv")},
            )
            resp_b = client_b.post(
                "/api/data/upload",
                files={"file": ("beta.csv", io.BytesIO(b"col_b1,col_b2\n10,x\n20,y\n30,z\n"), "text/csv")},
            )
            assert resp_a.status_code == 200
            assert resp_b.status_code == 200
            sid_a = resp_a.cookies["lab_session_id"]
            sid_b = resp_b.cookies["lab_session_id"]
            assert sid_a != sid_b

            sum_a = client_a.get("/api/data/summary").json()
            sum_b = client_b.get("/api/data/summary").json()
            assert sum_a["filename"] == "alpha.csv"
            assert sum_a["rows"] == 2
            assert sum_a["columns"] == 1

            assert sum_b["filename"] == "beta.csv"
            assert sum_b["rows"] == 3
            assert sum_b["columns"] == 2

            # Path traversal cookie on API must fail cleanly with 404, never 500
            client_a.cookies.set("lab_session_id", "../../other")
            bad_resp = client_a.get("/api/data/summary")
            assert bad_resp.status_code == 404
    finally:
        if sessions_dir.exists():
            shutil.rmtree(sessions_dir, ignore_errors=True)
