"""Phase 0 tests for environment normalization and production security checks."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.main import create_app


def test_app_env_is_normalized():
    """APP_ENV should be stripped and lowercased."""
    settings = Settings(
        _env_file=None,
        APP_ENV="  PrOdUcTiOn  ",
        SECRET_KEY="a" * 32,
        ADMIN_USERNAME="prod_admin",
        ADMIN_PASSWORD="StrongPassword!123",
    )
    assert settings.APP_ENV == "production"
    assert settings.is_production is True


@pytest.mark.parametrize(
    "bad_secret",
    ["change-me", "dev-secret-key-change-in-production", "short-secret", ""],
)
def test_production_rejects_insecure_secret_key(bad_secret: str):
    """Production mode must reject default, empty, or short SECRET_KEY values."""
    with pytest.raises(ValidationError, match="SECRET_KEY"):
        Settings(
            _env_file=None,
            APP_ENV="PRODUCTION",
            SECRET_KEY=bad_secret,
            ADMIN_USERNAME="prod_admin",
            ADMIN_PASSWORD="StrongPassword!123",
        )


@pytest.mark.parametrize(
    "username,password",
    [
        ("admin", "password"),
        ("prod_admin", "password"),
        ("prod_admin", ""),
        ("", "StrongPassword!123"),
    ],
)
def test_production_rejects_default_or_empty_admin_credentials(username: str, password: str):
    """Production mode must reject default or empty admin credentials."""
    with pytest.raises(ValidationError, match="ADMIN_USERNAME / ADMIN_PASSWORD"):
        Settings(
            _env_file=None,
            APP_ENV="Production",
            SECRET_KEY="x" * 32,
            ADMIN_USERNAME=username,
            ADMIN_PASSWORD=password,
        )


def test_production_startup_blocked_with_insecure_env(monkeypatch: pytest.MonkeyPatch):
    """App lifespan must fail to start in production when env has default secret/credentials."""
    monkeypatch.setenv("APP_ENV", "PRODUCTION")
    monkeypatch.setenv("SECRET_KEY", "change-me")
    monkeypatch.setenv("ADMIN_USERNAME", "admin")
    monkeypatch.setenv("ADMIN_PASSWORD", "password")
    get_settings.cache_clear()

    try:
        app = create_app()
        with pytest.raises(ValidationError):
            with TestClient(app):
                pass
    finally:
        get_settings.cache_clear()
