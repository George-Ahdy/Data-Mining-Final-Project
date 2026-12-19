"""Security utilities: password hashing, JWT tokens, and auth dependencies."""

from datetime import datetime, timedelta, timezone
import hmac
import jwt
from fastapi import HTTPException, Request, status
from passlib.context import CryptContext

from app.core.config import Settings, get_settings

ACCESS_TOKEN_COOKIE_NAME = "access_token"
JWT_ALGORITHM = "HS256"

_pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


class AuthenticationRedirectException(Exception):
    """Raised on protected HTML page routes when the user is not authenticated."""


def hash_password(plain_password: str) -> str:
    """Hash a plain-text password using bcrypt."""
    return _pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain-text password against a bcrypt hash."""
    if not plain_password or not hashed_password:
        return False
    return _pwd_context.verify(plain_password, hashed_password)


def verify_username(provided_username: str, expected_username: str) -> bool:
    """Constant-time comparison for username."""
    return hmac.compare_digest(provided_username.encode("utf-8"), expected_username.encode("utf-8"))


def create_access_token(subject: str, settings: Settings) -> str:
    """Create a signed JWT access token for the given subject."""
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": subject,
        "exp": expire,
    }
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str, settings: Settings) -> str | None:
    """Decode and validate a JWT access token. Returns subject or None if invalid."""
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[JWT_ALGORITHM])
        subject = payload.get("sub")
        return str(subject) if subject else None
    except jwt.PyJWTError:
        return None


def get_current_user_optional(request: Request) -> str | None:
    """Return the authenticated username from the httpOnly cookie, or None."""
    token = request.cookies.get(ACCESS_TOKEN_COOKIE_NAME)
    if not token:
        return None
    settings = get_settings()
    return decode_access_token(token, settings)


def get_current_user_page(request: Request) -> str:
    """Require authentication for HTML pages; redirect to /login if unauthenticated."""
    user = get_current_user_optional(request)
    if not user:
        raise AuthenticationRedirectException()
    return user


def get_current_user_api(request: Request) -> str:
    """Require authentication for API endpoints; return 401 JSON if unauthenticated."""
    user = get_current_user_optional(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    return user
