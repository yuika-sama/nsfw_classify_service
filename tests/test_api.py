"""Unit and API tests for the NSFW classification service."""

from __future__ import annotations

import io
from unittest.mock import MagicMock

import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app, classifier


def _make_png_bytes(color: tuple[int, int, int] = (120, 180, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _install_mock_model(logits_values: list[float]) -> None:
    mock_processor = MagicMock()
    mock_processor.return_value = MagicMock(
        to=MagicMock(return_value={"pixel_values": torch.zeros((1, 3, 32, 32))})
    )
    mock_model = MagicMock()
    mock_model.return_value = MagicMock(logits=torch.tensor([logits_values]))

    classifier.processor = mock_processor
    classifier.model = mock_model


def test_index_serves_demo_ui() -> None:
    client = TestClient(app)
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "Kiểm Duyệt Ảnh NSFW" in res.text


def test_health_endpoint() -> None:
    classifier.processor = None
    classifier.model = None
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "model" in body
    assert body["model_loaded"] is False


def test_classify_safe_image() -> None:
    # Label order: Anime Picture, Hentai, Normal, Pornography, Enticing or Sensual
    _install_mock_model([0.1, 0.0, 5.0, 0.0, 0.1])
    client = TestClient(app)

    res = client.post(
        "/classify",
        files={"file": ("safe.png", _make_png_bytes(), "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["is_nsfw"] is False
    assert body["top_label"] == "Normal"
    assert body["confidence"] > 0.9
    assert isinstance(body["latency_ms"], float)
    assert set(body["scores"].keys()) == {
        "Anime Picture",
        "Hentai",
        "Normal",
        "Pornography",
        "Enticing or Sensual",
    }


def test_classify_nsfw_image() -> None:
    _install_mock_model([0.0, 0.2, 0.1, 6.0, 0.1])
    client = TestClient(app)

    res = client.post(
        "/classify",
        files={"file": ("nsfw.png", _make_png_bytes(), "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["is_nsfw"] is True
    assert body["top_label"] == "Pornography"
    assert body["confidence"] > 0.9


def test_classify_rejects_non_image_content_type() -> None:
    client = TestClient(app)
    res = client.post(
        "/classify",
        files={"file": ("note.txt", b"hello", "text/plain")},
    )
    assert res.status_code == 400


def test_classify_rejects_corrupted_image() -> None:
    _install_mock_model([0.0, 0.0, 5.0, 0.0, 0.0])
    client = TestClient(app)
    res = client.post(
        "/classify",
        files={"file": ("broken.png", b"not-an-image", "image/png")},
    )
    assert res.status_code == 400
