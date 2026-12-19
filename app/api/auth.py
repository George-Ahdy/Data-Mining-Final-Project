"""Authentication routes: login page, login submission, and logout."""

from pathlib import Path
from fastapi import APIRouter, Form, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.core.config import get_settings
from app.core.security import (
    ACCESS_TOKEN_COOKIE_NAME,
    create_access_token,
    get_current_user_optional,
    verify_password,
    verify_username,
)

router = APIRouter(tags=["auth"])
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    """Render the login page, or redirect home if already authenticated."""
    if get_current_user_optional(request):
        return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"error": None, "username": ""},
    )


@router.post("/auth/login")
async def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
):
    """Validate credentials against .env admin user and set httpOnly JWT cookie."""
    settings = get_settings()
    admin_hash = getattr(request.app.state, "admin_password_hash", "")

    username_ok = verify_username(username.strip(), settings.ADMIN_USERNAME)
    password_ok = verify_password(password, admin_hash)

    if not (username_ok and password_ok):
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "error": "Invalid username or password.",
                "username": username,
            },
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    token = create_access_token(subject=settings.ADMIN_USERNAME, settings=settings)
    response = RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        key=ACCESS_TOKEN_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=settings.is_production,
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        path="/",
    )
    return response


@router.post("/auth/logout")
async def logout():
    """Clear the authentication cookie and redirect to the login page."""
    response = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    response.delete_cookie(key=ACCESS_TOKEN_COOKIE_NAME, path="/")
    return response
