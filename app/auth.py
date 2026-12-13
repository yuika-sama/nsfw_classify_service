"""API secret key verification dependencies for FastAPI routes."""

from __future__ import annotations

import hmac
import os

from fastapi import HTTPException, Request


def verify_env_api_key(request: Request, env_var: str) -> None:
    """Verify a configured secret key via X-API-Key or Authorization: Bearer <key>."""
    expected_key = os.getenv(env_var, "").strip()
    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail=f"{env_var} is not configured in .env / environment.",
        )

    x_api_key = request.headers.get("x-api-key", "").strip()
    auth_header = request.headers.get("authorization", "").strip()
    bearer_token = (
        auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
    )
    provided = x_api_key or bearer_token
    if not provided or not hmac.compare_digest(
        provided.encode("utf-8"), expected_key.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail=f"Invalid {env_var}.")


def require_api_key(request: Request) -> None:
    """Verify API_SECRET_KEY for classification endpoints."""
    verify_env_api_key(request, "API_SECRET_KEY")


def require_text_pool_key(request: Request) -> None:
    """Verify TEXT_POOL_API_KEY for lexicon update endpoint."""
    verify_env_api_key(request, "TEXT_POOL_API_KEY")
