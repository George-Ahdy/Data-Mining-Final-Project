"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_INSECURE_SECRET_KEYS = {
    "",
    "change-me",
    "dev-secret-key-change-in-production",
    "secret",
    "changeme",
}


class Settings(BaseSettings):
    """Typed application settings."""

    APP_ENV: str = "development"
    SECRET_KEY: str = "change-me"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 120
    ADMIN_USERNAME: str = "admin"
    ADMIN_PASSWORD: str = "password"
    MAX_UPLOAD_MB: int = 25
    RANDOM_STATE: int = 42
    LLM_PROVIDER: str = ""
    LLM_API_KEY: str = ""
    LLM_MODEL: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("APP_ENV", mode="before")
    @classmethod
    def normalize_app_env(cls, value: object) -> str:
        """Normalize APP_ENV to lowercase without surrounding whitespace."""
        if value is None:
            return "development"
        return str(value).strip().lower()

    @property
    def is_production(self) -> bool:
        """Return True when running in production mode."""
        return self.APP_ENV == "production"

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        """Prevent startup in production with insecure secrets or default admin credentials."""
        if not self.is_production:
            return self

        secret = self.SECRET_KEY.strip()
        if secret.lower() in _INSECURE_SECRET_KEYS or len(secret) < 32:
            raise ValueError(
                "SECRET_KEY must be a non-default secret of at least 32 characters in production."
            )

        if not self.ADMIN_USERNAME.strip() or self.ADMIN_PASSWORD in {"", "password"}:
            raise ValueError(
                "Default or empty ADMIN_USERNAME / ADMIN_PASSWORD cannot be used in production."
            )

        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
