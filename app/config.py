"""Configuration and classification thresholds for the NSFW classification service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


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
        default_factory=lambda: os.getenv(
            "NSFW_MODEL_NAME", "strangerguardhf/nsfw_image_detection"
        )
    )
    fallback_model_name: str = "strangerguardhf/nsfw-image-detection"
    preload_model: bool = field(
        default_factory=lambda: os.getenv("PRELOAD_MODEL", "false").lower()
        in {"1", "true", "yes"}
    )
    max_image_size_mb: int = field(
        default_factory=lambda: int(os.getenv("MAX_IMAGE_SIZE_MB", "20"))
    )
    thresholds: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_THRESHOLDS)
    )


settings = Settings()
