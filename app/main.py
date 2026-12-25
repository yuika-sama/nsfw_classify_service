"""FastAPI application for the standalone NSFW image & text classification service."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.auth import require_api_key, require_text_pool_key
from app.classifier import InvalidImageError, ModelLoadError, NSFWClassifier
from app.config import settings
from app.schemas import TextClassifyRequest, TextPoolUpdateRequest
from app.text_classifier import (
    InvalidLexiconUpdateError,
    InvalidTextError,
    VietnameseTextNSFWClassifier,
)

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
classifier = NSFWClassifier(settings)
text_classifier = VietnameseTextNSFWClassifier(settings)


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


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return structured JSON instead of plain-text 500 Internal Server Error."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error ({type(exc).__name__}). Check server logs for details."},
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
    except ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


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
