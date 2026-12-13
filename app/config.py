"""Configuration and classification thresholds for the NSFW classification service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv() -> None:
    """Load key=value pairs from .env if present (without overriding existing env vars)."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv()


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes"}


NSFW_LABELS: tuple[str, ...] = (
    "Anime Picture",
    "Hentai",
    "Normal",
    "Pornography",
    "Enticing or Sensual",
)

NSFW_BAD_LABELS: frozenset[str] = frozenset(
    {"Pornography", "Hentai", "Enticing or Sensual"}
)

DEFAULT_THRESHOLDS: dict[str, float] = {
    "Pornography": 0.50,
    "Hentai": 0.50,
    "Enticing or Sensual": 0.70,
}


@dataclass(frozen=True)
class Settings:
    """Service runtime configuration loaded from environment variables."""

    model_name: str = field(
        default_factory=lambda: _env_str(
            "NSFW_MODEL_NAME", "strangerguardhf/nsfw_image_detection"
        )
    )
    fallback_model_name: str = "strangerguardhf/nsfw-image-detection"
    text_model_name: str = field(
        default_factory=lambda: _env_str("TEXT_MODEL_NAME", "vi-nsfw-lexicon-b64-v1")
    )
    text_threshold: float = field(
        default_factory=lambda: _env_float("TEXT_TOXIC_THRESHOLD", 0.50)
    )
    max_text_length: int = field(
        default_factory=lambda: _env_int("MAX_TEXT_LENGTH", 20000)
    )
    preload_model: bool = field(
        default_factory=lambda: _env_bool("PRELOAD_MODEL", False)
    )
    max_image_size_mb: int = field(
        default_factory=lambda: _env_int("MAX_IMAGE_SIZE_MB", 20)
    )
    thresholds: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_THRESHOLDS)
    )


settings = Settings()
