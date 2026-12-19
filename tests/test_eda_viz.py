"""Phase 3 tests for EDA, interactive Visualization, filters, HTML export, and edge cases."""

import io
from pathlib import Path
import shutil

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.services import session_store


@pytest.fixture()
def eda_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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


def _upload_csv(client: TestClient, csv_text: str, filename: str = "eda.csv") -> None:
    resp = client.post(
        "/api/data/upload",
        files={"file": (filename, io.BytesIO(csv_text.encode("utf-8")), "text/csv")},
    )
    assert resp.status_code == 200


def test_eda_and_viz_routes_require_auth():
    """EDA and Visualization pages and APIs must block unauthenticated requests."""
    app = create_app()
    with TestClient(app) as client:
        for page in ["/lab/eda", "/lab/visualization"]:
            resp = client.get(page, follow_redirects=False)
            assert resp.status_code == 303
            assert resp.headers["location"] == "/login"

        assert client.get("/api/eda/descriptive").status_code == 401
        for ep in [
            "/api/eda/frequency",
            "/api/eda/groupby",
            "/api/eda/correlation",
            "/api/eda/univariate",
            "/api/eda/bivariate",
            "/api/eda/multivariate",
            "/api/viz/chart",
            "/api/viz/export-html",
        ]:
            assert client.post(ep, json={}).status_code == 401


def test_eda_descriptive_frequency_groupby_correlation_and_views(eda_client):
    """Verify descriptive stats, frequency, group-by, correlations, and uni/bi/multivariate."""
    client, _ = eda_client
    _upload_csv(
        client,
        "age,bp,const_num,group_cat\n"
        "20,110,5,A\n"
        "30,120,5,A\n"
        "40,130,5,B\n"
        "50,140,5,B\n"
        ",150,5,B\n",
    )

    desc = client.get("/api/eda/descriptive").json()
    assert desc["numeric_stats"]["age"]["mean"] == 35.0
    assert desc["numeric_stats"]["age"]["median"] == 35.0
    assert desc["numeric_stats"]["age"]["min"] == 20.0
    assert desc["numeric_stats"]["age"]["max"] == 50.0
    assert desc["numeric_stats"]["age"]["missing"] == 1
    assert desc["categorical_stats"]["group_cat"]["mode"] == "B"
    assert desc["categorical_stats"]["group_cat"]["mode_freq"] == 3

    freq = client.post("/api/eda/frequency", json={"column": "group_cat", "top_n": 10}).json()
    assert freq["items"][0]["value"] == "B"
    assert freq["items"][0]["count"] == 3

    gb = client.post(
        "/api/eda/groupby",
        json={"group_by": ["group_cat"], "target_column": "bp", "agg_func": "mean"},
    ).json()
    assert len(gb["rows"]) == 2
    assert "bp_mean" in gb["columns"]

    # Invalid group-by target (categorical for mean) -> 400
    bad_gb = client.post(
        "/api/eda/groupby",
        json={"group_by": ["age"], "target_column": "group_cat", "agg_func": "mean"},
    )
    assert bad_gb.status_code == 400

    # Pearson & Spearman correlations (const_num has NaN corr -> handled cleanly as None)
    for method in ("pearson", "spearman"):
        corr = client.post("/api/eda/correlation", json={"method": method}).json()
        assert corr["method"] == method
        assert corr["strongest_pair"]["col_a"] == "age"
        assert corr["strongest_pair"]["col_b"] == "bp"
        assert corr["strongest_pair"]["value"] == 1.0

    # Univariate, bivariate, multivariate
    uni = client.post("/api/eda/univariate", json={"column": "age"})
    assert uni.status_code == 200
    assert "figure" in uni.json() and uni.json()["insight"]

    bi = client.post("/api/eda/bivariate", json={"x_column": "group_cat", "y_column": "bp"})
    assert bi.status_code == 200
    assert bi.json()["relationship_type"] == "categorical_vs_numeric"

    multi = client.post("/api/eda/multivariate", json={"columns": ["age", "bp"], "color_column": "group_cat"})
    assert multi.status_code == 200
    assert "data" in multi.json()["figure"]

    assert client.get("/lab/eda").status_code == 200


def test_eda_edge_cases_only_categorical_and_only_numeric(eda_client):
    """Handle datasets with only categorical or only numeric columns gracefully."""
    client, _ = eda_client

    # Categorical-only dataset
    _upload_csv(client, "c1,c2\na,x\nb,y\na,x\n")
    desc_cat = client.get("/api/eda/descriptive").json()
    assert desc_cat["numeric_stats"] == {}
    assert "c1" in desc_cat["categorical_stats"]

    corr_cat = client.post("/api/eda/correlation", json={"method": "pearson"}).json()
    assert corr_cat["matrix"] == []
    assert "At least 2 numeric columns" in corr_cat["note"]

    # Heatmap on categorical-only -> 400
    bad_hm = client.post("/api/viz/chart", json={"chart_type": "heatmap"})
    assert bad_hm.status_code == 400

    # Numeric-only dataset
    _upload_csv(client, "n1,n2\n1,2\n3,4\n5,6\n")
    desc_num = client.get("/api/eda/descriptive").json()
    assert desc_num["categorical_stats"] == {}
    assert "n1" in desc_num["numeric_stats"]


@pytest.mark.parametrize(
    "payload",
    [
        {"chart_type": "histogram", "x_column": "age"},
        {"chart_type": "bar", "x_column": "city", "y_column": "income"},
        {"chart_type": "pie", "x_column": "city"},
        {"chart_type": "box", "x_column": "city", "y_column": "income"},
        {"chart_type": "scatter", "x_column": "age", "y_column": "income", "color_column": "city"},
        {"chart_type": "line", "x_column": "age", "y_column": "income"},
        {"chart_type": "heatmap"},
        {"chart_type": "count", "x_column": "city", "color_column": "tier"},
    ],
)
def test_all_required_chart_types_and_html_export(eda_client, payload: dict):
    """Build all 8 required chart types and export HTML cleanly."""
    client, _ = eda_client
    _upload_csv(
        client,
        "age,income,city,tier\n"
        "25,3000,Cairo,A\n"
        "35,5000,Cairo,B\n"
        "45,7000,Alex,A\n"
        "55,9000,Giza,B\n",
    )

    resp = client.post("/api/viz/chart", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["insight"] != ""
    assert "data" in body["figure"]
    assert "layout" in body["figure"]
    assert body["figure"]["layout"]["title"]["text"]

    if payload["chart_type"] == "scatter":
        export_resp = client.post(
            "/api/viz/export-html",
            json={"figure": body["figure"], "title": "scatter_test"},
        )
        assert export_resp.status_code == 200
        assert "text/html" in export_resp.headers["content-type"]
        assert "plotly" in export_resp.text.lower()


def test_viz_filters_and_invalid_configurations(eda_client):
    """Verify numeric/categorical filters and 400 errors for invalid columns/types."""
    client, _ = eda_client
    _upload_csv(client, "age,income,city\n20,1000,Cairo\n40,4000,Alex\n60,8000,Giza\n")

    filtered = client.post(
        "/api/viz/chart",
        json={
            "chart_type": "scatter",
            "x_column": "age",
            "y_column": "income",
            "filters": {
                "numeric_ranges": {"age": [25, 65]},
                "categorical_values": {"city": ["Alex", "Giza"]},
            },
        },
    )
    assert filtered.status_code == 200
    assert filtered.json()["rows_before_filter"] == 3
    assert filtered.json()["rows_after_filter"] == 2

    # Incompatible column type (histogram on categorical)
    assert client.post("/api/viz/chart", json={"chart_type": "histogram", "x_column": "city"}).status_code == 400
    # Non-existent column
    assert client.post("/api/viz/chart", json={"chart_type": "count", "x_column": "nope"}).status_code == 400
    # Filter matching 0 rows
    empty_filter = client.post(
        "/api/viz/chart",
        json={
            "chart_type": "histogram",
            "x_column": "age",
            "filters": {"numeric_ranges": {"age": [100, 200]}},
        },
    )
    assert empty_filter.status_code == 400
    assert client.get("/lab/visualization").status_code == 200


def test_eda_and_viz_session_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Two sessions must see only their own working datasets in EDA and Viz."""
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
            _upload_csv(c1, "alpha_num\n1\n2\n", "one.csv")
            _upload_csv(c2, "beta_num\n10\n20\n", "two.csv")

            d1 = c1.get("/api/eda/descriptive").json()
            d2 = c2.get("/api/eda/descriptive").json()
            assert "alpha_num" in d1["numeric_stats"]
            assert "beta_num" not in d1["numeric_stats"]
            assert "beta_num" in d2["numeric_stats"]
            assert "alpha_num" not in d2["numeric_stats"]
    finally:
        if sessions_dir.exists():
            shutil.rmtree(sessions_dir, ignore_errors=True)
