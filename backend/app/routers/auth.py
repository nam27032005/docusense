"""Auth router: issue demo JWTs."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth.jwt import authenticate, create_access_token
from app.auth.rate_limit import rate_limit
from app.models.schemas import TokenRequest, TokenResponse

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/token", response_model=TokenResponse, dependencies=[Depends(rate_limit)])
async def issue_token(body: TokenRequest) -> TokenResponse:
    if not authenticate(body.username, body.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )
    token, expires_in = create_access_token(subject=body.username)
    return TokenResponse(access_token=token, expires_in=expires_in)
