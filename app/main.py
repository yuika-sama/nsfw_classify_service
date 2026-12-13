"""FastAPI application for the standalone NSFW image classification service."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.classifier import InvalidImageError, NSFWClassifier
from app.config import settings

STATIC_DIR = Path(__file__).resolve().parent / "static"
classifier = NSFWClassifier(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.preload_model:
        classifier.load()
    yield


app = FastAPI(
    title="NSFW Image Classification Service",
    description="Standalone CPU-based NSFW image moderation API using SigLIP.",
    version="1.0.0",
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
        "model": settings.model_name,
        "model_loaded": classifier.is_loaded,
    }


@app.post("/classify")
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
