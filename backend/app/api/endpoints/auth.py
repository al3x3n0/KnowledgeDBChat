"""
Authentication-related API endpoints.
"""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from loguru import logger
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.rate_limit import AUTH_LIMIT, limiter
from app.core.tokens import decode_access_token
from app.models.user import User
from app.modules.identity.application.directory_accounts import SELF_REGISTRATION
from app.schemas.auth import (
    SessionUserResponse,
    SignInOptions,
    TokenResponse,
    UserRegister,
)
from app.services.auth_service import AuthService
from app.services.ldap_service import LdapUnavailable

router = APIRouter()
auth_service = AuthService()
security = HTTPBearer()


async def get_user_from_token(token: str) -> Optional[User]:
    """Resolve a raw JWT access token to an active user.

    Used by WebSocket endpoints that cannot rely on the standard dependency
    chain (tokens arrive as a query param, not a header). Returns ``None`` when
    the token is missing/invalid or the user is inactive.
    """
    user_id = decode_access_token(token)
    if not user_id:
        return None

    # Reference the module attribute at call time so tests can monkeypatch the
    # session factory on app.core.database.
    from app.core import database as core_database

    async with core_database.async_session_factory() as db:
        user = await auth_service.get_user_by_id(str(user_id), db)
    if user is None or not user.is_active:
        return None
    return user


async def get_current_active_user(
    current_user: User = Depends(auth_service.get_current_user),
) -> User:
    """
    Backwards-compatible dependency used by many endpoints.

    "Active" is enforced by AuthService.get_current_user already; we keep this alias
    to avoid import churn across endpoints.
    """
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="User account is disabled"
        )
    return current_user


def self_registration_allowed() -> bool:
    """``AUTH_SELF_REGISTRATION``, or, unset, "unless LDAP is on"."""
    from app.core.config import settings

    configured = getattr(settings, "AUTH_SELF_REGISTRATION", None)
    if configured is not None:
        return bool(configured)
    return not bool(getattr(settings, "LDAP_ENABLED", False))


@router.get("/options", response_model=SignInOptions)
async def sign_in_options():
    """What the sign-in page offers. Public: it is read before anyone signs in."""
    from app.services.ldap_service import ldap_service

    return SignInOptions(
        self_registration=self_registration_allowed(),
        directory=bool(ldap_service.is_configured()),
    )


@router.post("/register", response_model=TokenResponse)
@limiter.limit(AUTH_LIMIT)
async def register(
    request: Request, user_data: UserRegister, db: AsyncSession = Depends(get_db)
):
    """Register a new user and return an access token."""
    if not self_registration_allowed():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Accounts here come from the directory: sign in with your "
            "directory username and password.",
        )
    try:
        user = await auth_service.create_user(
            username=user_data.username,
            email=user_data.email,
            password=user_data.password,
            full_name=user_data.full_name,
            db=db,
            origin=SELF_REGISTRATION,
        )
        access_token = auth_service.create_access_token(user.id)
        return TokenResponse(
            access_token=access_token,
            token_type="bearer",
            user=SessionUserResponse.model_validate(user),
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except SQLAlchemyTimeoutError:
        # Let global handler return 503 + Retry-After
        raise
    except SQLAlchemyError as e:
        logger.error(f"Registration DB error: {e}")
        raise HTTPException(
            status_code=503, detail="Database is temporarily unavailable"
        )
    except Exception as e:
        logger.error(f"Registration error: {e}")
        raise HTTPException(status_code=500, detail="Registration failed")


@router.post("/login", response_model=TokenResponse)
@limiter.limit(AUTH_LIMIT)
async def login(request: Request, db: AsyncSession = Depends(get_db)):
    """Login user and return access token.

    Accepts either a form-encoded body (OAuth2 password flow) or a JSON body
    ``{"username": ..., "password": ...}`` for backwards compatibility with the
    web client.
    """
    try:
        username: Optional[str] = None
        password: Optional[str] = None

        content_type = request.headers.get("content-type", "")
        if "application/json" in content_type:
            try:
                body = await request.json()
            except Exception:
                body = {}
            if isinstance(body, dict):
                username = body.get("username")
                password = body.get("password")
        else:
            form = await request.form()
            username = form.get("username")
            password = form.get("password")

        if not username or not password:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="username and password are required",
            )

        try:
            user = await auth_service.authenticate_user(
                username=username, password=password, db=db
            )
        except LdapUnavailable:
            # Said as what it is. This answered "Incorrect username or
            # password" during an outage, and people reset passwords that
            # were fine.
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The directory could not be reached, so your password "
                "could not be checked. Try again shortly.",
                headers={"Retry-After": "30"},
            )

        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect username or password",
            )

        access_token = auth_service.create_access_token(user.id)

        # Update last login
        user.last_login = datetime.utcnow()
        user.login_count += 1
        await db.commit()

        return TokenResponse(
            access_token=access_token,
            token_type="bearer",
            user=SessionUserResponse.model_validate(user),
        )

    except HTTPException:
        raise
    except SQLAlchemyTimeoutError:
        # Let global handler return 503 + Retry-After
        raise
    except SQLAlchemyError as e:
        logger.error(f"Login DB error: {e}")
        raise HTTPException(
            status_code=503, detail="Database is temporarily unavailable"
        )
    except OSError as e:
        logger.error(f"Login backend network error: {e}")
        raise HTTPException(
            status_code=503, detail="Authentication backend is temporarily unavailable"
        )
    except Exception as e:
        logger.error(f"Login error: {e}")
        raise HTTPException(status_code=500, detail="Login failed")


@router.get("/me", response_model=SessionUserResponse)
async def get_current_user_info(
    current_user: User = Depends(auth_service.get_current_user),
):
    """Get current user information."""
    return SessionUserResponse.model_validate(current_user)


@router.post("/logout")
async def logout():
    """Logout user (client-side token removal)."""
    return {"message": "Successfully logged out"}


@router.post("/refresh", response_model=TokenResponse)
async def refresh_token(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: AsyncSession = Depends(get_db),
):
    """Refresh access token."""
    try:
        user_id = decode_access_token(credentials.credentials)
        if not user_id:
            raise HTTPException(status_code=401, detail="Invalid token")

        user = await auth_service.get_user_by_id(user_id, db)
        if not user:
            raise HTTPException(status_code=401, detail="User not found")
        # A deactivated user's token is not renewed. It used to be: the
        # account check lived in the dependency that reads tokens, not here.
        if not user.is_active:
            raise HTTPException(status_code=403, detail="User account is disabled")

        # Create new token
        new_token = auth_service.create_access_token(user.id)

        return TokenResponse(
            access_token=new_token,
            token_type="bearer",
            user=SessionUserResponse.model_validate(user),
        )

    except HTTPException:
        # Ours, above. Without this the catch-all below turned each 401 into
        # a 500 "Token refresh failed".
        raise
    except SQLAlchemyTimeoutError:
        raise
    except SQLAlchemyError as e:
        logger.error(f"Token refresh DB error: {e}")
        raise HTTPException(
            status_code=503, detail="Database is temporarily unavailable"
        )
    except Exception as e:
        logger.error(f"Token refresh error: {e}")
        raise HTTPException(status_code=500, detail="Token refresh failed")
