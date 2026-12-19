"""Phase 0 tests for configuration, authentication, and protected routes."""

from datetime import datetime, timedelta, timezone
import jwt
import pytest
from fastapi import Depends
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.security import JWT_ALGORITHM, get_current_user_api
from app.main import create_app


@pytest.fixture()
def client():
    """Create a TestClient with lifespan active."""
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("path", ["/", "/lab", "/diseases"])
def test_protected_routes_redirect_when_unauthenticated(client: TestClient, path: str):
    """Unauthenticated requests to protected routes must redirect to /login."""
    response = client.get(path, follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_login_page_renders(client: TestClient):
    """GET /login should render the login form."""
    response = client.get("/login")
    assert response.status_code == 200
    assert "Sign In" in response.text
    assert 'name="username"' in response.text
    assert 'name="password"' in response.text


def test_wrong_login_rejected(client: TestClient):
    """POST /auth/login with wrong credentials must return 401 and no cookie."""
    settings = get_settings()
    response = client.post(
        "/auth/login",
        data={"username": settings.ADMIN_USERNAME, "password": "wrong-password"},
        follow_redirects=False,
    )
    assert response.status_code == 401
    assert "Invalid username or password." in response.text
    assert "access_token" not in response.cookies


def test_valid_login_reaches_home_and_logout_blocks_again(client: TestClient):
    """Valid login sets httpOnly cookie, reaches home with both cards, and logout clears it."""
    settings = get_settings()
    login_resp = client.post(
        "/auth/login",
        data={"username": settings.ADMIN_USERNAME, "password": settings.ADMIN_PASSWORD},
        follow_redirects=False,
    )
    assert login_resp.status_code == 303
    assert login_resp.headers["location"] == "/"
    assert "access_token" in login_resp.cookies

    set_cookie_headers = login_resp.headers.get_list("set-cookie")
    auth_cookie_header = next(
        (h for h in set_cookie_headers if h.startswith("access_token=")),
        "",
    )
    assert "httponly" in auth_cookie_header.lower()
    assert "samesite=lax" in auth_cookie_header.lower()

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert "Data Lab" in home_resp.text
    assert "Disease Prediction" in home_resp.text
    assert "Logout" in home_resp.text

    lab_resp = client.get("/lab")
    assert lab_resp.status_code == 200
    assert "Data Lab" in lab_resp.text

    diseases_resp = client.get("/diseases")
    assert diseases_resp.status_code == 200
    assert "Disease Prediction" in diseases_resp.text

    logout_resp = client.post("/auth/logout", follow_redirects=False)
    assert logout_resp.status_code == 303
    assert logout_resp.headers["location"] == "/login"

    logout_cookies = logout_resp.headers.get_list("set-cookie")
    deleted_header = next(
        (h for h in logout_cookies if h.startswith("access_token=")),
        "",
    )
    assert deleted_header != ""
    assert "max-age=0" in deleted_header.lower() or 'access_token=""' in deleted_header.lower()

    after_logout = client.get("/", follow_redirects=False)
    assert after_logout.status_code == 303
    assert after_logout.headers["location"] == "/login"


def test_invalid_jwt_cookie_rejected(client: TestClient):
    """Tampered JWT cookie must not grant access."""
    client.cookies.set("access_token", "invalid.jwt.token")
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_expired_jwt_cookie_rejected(client: TestClient):
    """Expired JWT cookie must be rejected and redirect to /login."""
    settings = get_settings()
    expired_payload = {
        "sub": settings.ADMIN_USERNAME,
        "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
    }
    expired_token = jwt.encode(expired_payload, settings.SECRET_KEY, algorithm=JWT_ALGORITHM)
    client.cookies.set("access_token", expired_token)

    response = client.get("/", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_api_authentication_returns_401_instead_of_redirect():
    """API endpoints protected by get_current_user_api must return 401 JSON, not redirect."""
    app = create_app()

    @app.get("/api/test-protected")
    async def _test_api_route(current_user: str = Depends(get_current_user_api)):
        return {"user": current_user}

    with TestClient(app) as api_client:
        unauth_resp = api_client.get("/api/test-protected", follow_redirects=False)
        assert unauth_resp.status_code == 401
        assert unauth_resp.json() == {"detail": "Not authenticated"}

        settings = get_settings()
        api_client.post(
            "/auth/login",
            data={"username": settings.ADMIN_USERNAME, "password": settings.ADMIN_PASSWORD},
            follow_redirects=False,
        )
        auth_resp = api_client.get("/api/test-protected")
        assert auth_resp.status_code == 200
        assert auth_resp.json() == {"user": settings.ADMIN_USERNAME}
