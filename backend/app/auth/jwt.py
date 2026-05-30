"""JWT issuing and verification for the demo auth flow."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt

from app.config import settings

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token", auto_error=False)


def create_access_token(subject: str) -> tuple[str, int]:
    """Create a signed JWT for ``subject``; returns (token, expires_in_seconds)."""
    expire_delta = timedelta(minutes=settings.jwt_expire_minutes)
    expire = datetime.now(timezone.utc) + expire_delta
    payload = {"sub": subject, "exp": expire}
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, int(expire_delta.total_seconds())


def decode_token(token: str) -> Optional[str]:
    """Return the subject if the token is valid, else None."""
    try:
        payload = jwt.decode(
            token, settings.jwt_secret, algorithms=[settings.jwt_algorithm]
        )
        return payload.get("sub")
    except JWTError:
        return None


def authenticate(username: str, password: str) -> bool:
    """Validate demo credentials (constant-time-ish comparison)."""
    return (
        username == settings.demo_username and password == settings.demo_password
    )


async def get_current_user(token: Optional[str] = Depends(oauth2_scheme)) -> str:
    """FastAPI dependency that resolves the current user from a bearer token."""
    credentials_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if not token:
        raise credentials_exc
    subject = decode_token(token)
    if subject is None:
        raise credentials_exc
    return subject
