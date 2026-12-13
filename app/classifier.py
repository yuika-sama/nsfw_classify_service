"""CPU-based NSFW image classifier using SigLIP."""

from __future__ import annotations

import io
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError

from app.config import NSFW_BAD_LABELS, NSFW_LABELS, Settings, settings

logger = logging.getLogger(__name__)


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as a valid image."""


class NSFWClassifier:
    """Thread-safe lazy-loading CPU classifier for NSFW image detection."""

    def __init__(self, config: Settings = settings) -> None:
        self.config = config
        self.processor: Any = None
        self.model: Any = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.processor is not None

    def _clear_corrupt_cache(self) -> None:
        hf_home = Path(
            os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        )
        for repo_dir_name in (
            "models--strangerguardhf--nsfw_image_detection",
            "models--strangerguardhf--nsfw-image-detection",
        ):
            repo_dir = hf_home / "hub" / repo_dir_name
            if repo_dir.exists():
                logger.info("Removing potentially corrupt HF cache at %s", repo_dir)
                shutil.rmtree(repo_dir, ignore_errors=True)

    def _load_from_hub(
        self,
        model_id: str,
        *,
        local_files_only: bool = False,
        force_download: bool = False,
    ) -> tuple[Any, Any]:
        from transformers import AutoImageProcessor, SiglipForImageClassification

        processor = AutoImageProcessor.from_pretrained(
            model_id,
            local_files_only=local_files_only,
            force_download=force_download,
        )
        model = SiglipForImageClassification.from_pretrained(
            model_id,
            local_files_only=local_files_only,
            force_download=force_download,
        ).to("cpu")
        return processor, model

    def load(self) -> tuple[Any, Any]:
        """Load the SigLIP processor and model onto CPU (thread-safe)."""
        if self.is_loaded:
            return self.processor, self.model

        with self._lock:
            if self.is_loaded:
                return self.processor, self.model

            model_name = self.config.model_name
            logger.info("Loading NSFW model (%s) on CPU...", model_name)

            try:
                try:
                    processor, model = self._load_from_hub(
                        model_name, local_files_only=True
                    )
                except OSError:
                    processor, model = self._load_from_hub(model_name)
            except Exception as exc:
                logger.warning(
                    "Initial NSFW model load failed (%s). Clearing cache and retrying...",
                    exc,
                )
                self._clear_corrupt_cache()
                try:
                    processor, model = self._load_from_hub(
                        model_name, force_download=True
                    )
                except Exception:
                    processor, model = self._load_from_hub(
                        self.config.fallback_model_name, force_download=True
                    )

            model.eval()
            self.processor = processor
            self.model = model
            logger.info("NSFW model loaded successfully on CPU.")
            return self.processor, self.model

    def classify_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        """Decode image bytes and run NSFW classification."""
        if not image_bytes:
            raise InvalidImageError("Empty image payload.")

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                rgb_image = img.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidImageError("Uploaded file is not a valid image.") from exc

        return self.classify_image(rgb_image)

    def classify_image(self, image: Image.Image) -> dict[str, Any]:
        """Run NSFW classification on a PIL Image."""
        processor, model = self.load()
        rgb_image = image.convert("RGB") if image.mode != "RGB" else image

        start = time.perf_counter()
        with torch.no_grad():
            inputs = processor(images=rgb_image, return_tensors="pt").to("cpu")
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].tolist()
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        scores = {
            NSFW_LABELS[i]: round(float(probs[i]), 4)
            for i in range(min(len(NSFW_LABELS), len(probs)))
        }
        top_label = max(scores, key=scores.get)
        confidence = scores[top_label]

        is_nsfw = any(
            scores.get(label, 0.0) >= threshold
            for label, threshold in self.config.thresholds.items()
        ) or (top_label in NSFW_BAD_LABELS)

        return {
            "ok": True,
            "is_nsfw": is_nsfw,
            "top_label": top_label,
            "confidence": confidence,
            "scores": scores,
            "latency_ms": latency_ms,
        }
