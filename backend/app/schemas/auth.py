"""
Authentication-related Pydantic schemas.
"""

from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserLogin(BaseModel):
    """Schema for user login."""

    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=6, max_length=100)


class UserRegister(BaseModel):
    """Schema for user registration."""

    username: str = Field(..., min_length=3, max_length=50)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=100)
    full_name: Optional[str] = Field(None, max_length=200)


class ProfileUpdate(BaseModel):
    """The only profile field a local account can edit."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    full_name: Optional[str] = Field(..., max_length=200)


class UserResponse(BaseModel):
    """Schema for user response."""

    id: UUID
    username: str
    email: str
    full_name: Optional[str]
    role: str
    is_active: bool
    is_verified: bool
    avatar_url: Optional[str]
    last_login: Optional[datetime]
    login_count: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class SessionUserResponse(UserResponse):
    """Account settings for the signed-in user, omitted from user lists."""

    auth_provider: str = "local"


class TokenResponse(BaseModel):
    """Schema for token response."""

    access_token: str
    token_type: str
    user: SessionUserResponse


class PasswordChange(BaseModel):
    """Schema for password change."""

    current_password: str = Field(..., min_length=6, max_length=100)
    new_password: str = Field(..., min_length=6, max_length=100)


class SignInOptions(BaseModel):
    """What the sign-in page should offer."""

    #: Whether "Sign up" creates a local account here.
    self_registration: bool
    #: Whether a directory (LDAP) is the source of accounts.
    directory: bool
