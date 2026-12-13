"""FastAPI application for the standalone NSFW image & text classification service."""

from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.classifier import InvalidImageError, NSFWClassifier
from app.config import settings
from app.text_classifier import (
    InvalidLexiconUpdateError,
    InvalidTextError,
    VietnameseTextNSFWClassifier,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
classifier = NSFWClassifier(settings)
text_classifier = VietnameseTextNSFWClassifier(settings)


class TextClassifyRequest(BaseModel):
    """Request payload for text NSFW / toxicity classification."""

    text: str


class TextPoolUpdateRequest(BaseModel):
    """Request payload to append new terms to the base64 text pool."""

    category: str
    terms: list[str]


def _verify_env_api_key(request: Request, env_var: str) -> None:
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
    _verify_env_api_key(request, "API_SECRET_KEY")


def require_text_pool_key(request: Request) -> None:
    """Verify TEXT_POOL_API_KEY for lexicon update endpoint."""
    _verify_env_api_key(request, "TEXT_POOL_API_KEY")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.preload_model:
        classifier.load()
        text_classifier.load()
    yield


app = FastAPI(
    title="NSFW Classification Service",
    description="Standalone CPU-based NSFW image & Vietnamese text moderation API.",
    version="1.2.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the interactive demo UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness and model readiness endpoint."""
    return {
        "status": "ok",
        "auth_required": True,
        "auth_configured": bool(os.getenv("API_SECRET_KEY", "").strip()),
        "model": settings.model_name,
        "model_loaded": classifier.is_loaded,
        "text_model": settings.text_model_name,
        "text_model_loaded": text_classifier.is_loaded,
    }


@app.post("/classify", dependencies=[Depends(require_api_key)])
async def classify(file: UploadFile = File(...)) -> dict[str, object]:
    """Classify an uploaded image as Safe or NSFW with confidence scores and latency."""
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported media type '{file.content_type}'. Please upload an image.",
        )

    max_bytes = settings.max_image_size_mb * 1024 * 1024
    image_bytes = await file.read()
    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum allowed size of {settings.max_image_size_mb} MB.",
        )

    try:
        return classifier.classify_bytes(image_bytes)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/classify-text", dependencies=[Depends(require_api_key)])
async def classify_text(payload: TextClassifyRequest) -> dict[str, object]:
    """Classify Vietnamese text for profanity and explicit 18+ content."""
    try:
        return text_classifier.classify_text(payload.text)
    except InvalidTextError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/text-pool", dependencies=[Depends(require_text_pool_key)])
async def update_text_pool(payload: TextPoolUpdateRequest) -> dict[str, object]:
    """Append new terms into the base64 text pool and hot-reload matchers."""
    try:
        return text_classifier.add_terms(payload.category, payload.terms)
    except InvalidLexiconUpdateError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
