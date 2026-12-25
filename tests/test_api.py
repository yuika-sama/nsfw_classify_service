"""Unit and API tests for the NSFW image & Vietnamese text classification service."""

from __future__ import annotations

import io
from unittest.mock import MagicMock

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app, classifier

TEST_API_KEY = "test-api-secret-key"


@pytest.fixture(autouse=True)
def _set_test_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_SECRET_KEY", TEST_API_KEY)


def _auth_client() -> TestClient:
    return TestClient(app, headers={"X-API-Key": TEST_API_KEY})


def _make_png_bytes(color: tuple[int, int, int] = (120, 180, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _install_mock_image_model(logits_values: list[float]) -> None:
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
    assert "Kiểm Duyệt Ảnh &amp; Văn Bản NSFW" in res.text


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
    assert body["text_model"] == "vi-nsfw-lexicon-b64-v1"
    assert body["text_model_loaded"] is True


def test_classify_safe_image() -> None:
    _install_mock_image_model([0.1, 0.0, 5.0, 0.0, 0.1])
    client = _auth_client()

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


def test_classify_nsfw_image() -> None:
    _install_mock_image_model([0.0, 0.2, 0.1, 6.0, 0.1])
    client = _auth_client()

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
    client = _auth_client()
    res = client.post(
        "/classify",
        files={"file": ("note.txt", b"hello", "text/plain")},
    )
    assert res.status_code == 400


def test_classify_rejects_corrupted_image() -> None:
    _install_mock_image_model([0.0, 0.0, 5.0, 0.0, 0.0])
    client = _auth_client()
    res = client.post(
        "/classify",
        files={"file": ("broken.png", b"not-an-image", "image/png")},
    )
    assert res.status_code == 400


def test_classify_text_safe() -> None:
    client = _auth_client()
    res = client.post("/classify-text", json={"text": "Chúc bạn một ngày tốt lành!"})
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["is_nsfw"] is False
    assert body["top_label"] == "clean"
    assert body["scores"]["clean"] >= 0.9


def test_classify_text_profanity_and_obfuscated() -> None:
    client = _auth_client()
    res = client.post("/classify-text", json={"text": "Đồ óc chó đ.m mày v*l"})
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["is_nsfw"] is True
    assert body["top_label"] == "profanity"
    assert body["scores"]["profanity"] >= 0.5


def test_classify_text_erotica_story() -> None:
    client = _auth_client()
    res = client.post(
        "/classify-text",
        json={"text": "Hắn cởi đồ rồi vuốt ve bầu ngực và làm tình trong tiếng rên rỉ."},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["is_nsfw"] is True
    assert body["top_label"] == "erotica"
    assert body["scores"]["erotica"] >= 0.5


def test_classify_text_medical_single_term_not_flagged() -> None:
    client = _auth_client()
    res = client.post(
        "/classify-text",
        json={"text": "Bác sĩ tư vấn cách chăm sóc sức khỏe âm đạo định kỳ."},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["is_nsfw"] is False


def test_classify_text_rejects_empty() -> None:
    client = _auth_client()
    res = client.post("/classify-text", json={"text": "   "})
    assert res.status_code == 400


def test_classify_text_unaccented_profanity_and_erotica() -> None:
    client = _auth_client()

    res_prof = client.post("/classify-text", json={"text": "dit me may thang oc cho"})
    assert res_prof.status_code == 200
    assert res_prof.json()["is_nsfw"] is True
    assert res_prof.json()["top_label"] == "profanity"

    res_ero = client.post(
        "/classify-text",
        json={"text": "han coi do roi vuot ve bau nguc va lam tinh trong tieng ren ri"},
    )
    assert res_ero.status_code == 200
    assert res_ero.json()["is_nsfw"] is True
    assert res_ero.json()["top_label"] == "erotica"


def test_classify_text_d_instead_of_d_bar() -> None:
    client = _auth_client()

    res_prof = client.post("/classify-text", json={"text": "dịt mẹ mày đồ óc chó"})
    assert res_prof.status_code == 200
    assert res_prof.json()["is_nsfw"] is True

    res_ero = client.post("/classify-text", json={"text": "hắn cởi dồ rồi làm tình"})
    assert res_ero.status_code == 200
    assert res_ero.json()["is_nsfw"] is True
    assert res_ero.json()["top_label"] == "erotica"


def test_classify_text_no_false_positive_on_common_accented_words() -> None:
    client = _auth_client()
    res = client.post(
        "/classify-text",
        json={
            "text": "Ngôi nhà lớn đủ dài, bộ máy hoạt động tốt và nhớ đeo khẩu trang."
        },
    )
    assert res.status_code == 200
    assert res.json()["is_nsfw"] is False


def test_text_pool_requires_api_key_and_updates_lexicon(tmp_path, monkeypatch) -> None:
    import shutil
    from app.main import text_classifier

    temp_b64 = tmp_path / "vi_nsfw_lexicon.b64"
    shutil.copy2(text_classifier.lexicon_path, temp_b64)
    monkeypatch.setattr(text_classifier, "lexicon_path", temp_b64)
    text_classifier.reload()

    client = TestClient(app)

    # 1. Missing TEXT_POOL_API_KEY in env -> 503
    monkeypatch.delenv("TEXT_POOL_API_KEY", raising=False)
    res_unconfigured = client.post(
        "/text-pool",
        json={"category": "profanity_strong", "terms": ["từ_test_mới"]},
    )
    assert res_unconfigured.status_code == 503

    # 2. Wrong API key -> 401
    monkeypatch.setenv("TEXT_POOL_API_KEY", "super-secret-123")
    res_bad_key = client.post(
        "/text-pool",
        headers={"X-API-Key": "wrong-key"},
        json={"category": "profanity_strong", "terms": ["từ_test_mới"]},
    )
    assert res_bad_key.status_code == 401

    # 3. Valid API key -> 200 and hot-reloaded immediately
    res_ok = client.post(
        "/text-pool",
        headers={"Authorization": "Bearer super-secret-123"},
        json={"category": "profanity_strong", "terms": ["từ_test_mới"]},
    )
    assert res_ok.status_code == 200
    assert res_ok.json()["added"] == ["từ_test_mới"]

    res_check = _auth_client().post("/classify-text", json={"text": "câu có từ_test_mới"})
    assert res_check.status_code == 200
    assert res_check.json()["is_nsfw"] is True


def test_classify_requires_api_secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_mock_image_model([0.1, 0.0, 5.0, 0.0, 0.1])
    raw_client = TestClient(app)

    # 1. Missing API_SECRET_KEY in env -> 503
    monkeypatch.delenv("API_SECRET_KEY", raising=False)
    res_unconfigured = raw_client.post("/classify-text", json={"text": "xin chào"})
    assert res_unconfigured.status_code == 503

    # 2. Missing or invalid key -> 401
    monkeypatch.setenv("API_SECRET_KEY", "prod-secret-999")
    res_missing = raw_client.post("/classify-text", json={"text": "xin chào"})
    assert res_missing.status_code == 401

    res_wrong = raw_client.post(
        "/classify",
        headers={"X-API-Key": "wrong-key"},
        files={"file": ("safe.png", _make_png_bytes(), "image/png")},
    )
    assert res_wrong.status_code == 401

    # 3. Valid Bearer token or X-API-Key -> 200
    res_bearer = raw_client.post(
        "/classify-text",
        headers={"Authorization": "Bearer prod-secret-999"},
        json={"text": "xin chào"},
    )
    assert res_bearer.status_code == 200


def test_classify_returns_json_on_model_load_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.classifier import ModelLoadError

    def _boom(_: bytes) -> dict[str, object]:
        raise ModelLoadError("Failed to load image classification model (PermissionError): denied")

    monkeypatch.setattr(classifier, "classify_bytes", _boom)
    client = _auth_client()
    res = client.post(
        "/classify",
        files={"file": ("safe.png", _make_png_bytes(), "image/png")},
    )
    assert res.status_code == 503
    assert "application/json" in res.headers["content-type"]
    assert "PermissionError" in res.json()["detail"]


def test_classify_returns_json_on_unexpected_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(_: bytes) -> dict[str, object]:
        raise RuntimeError("boom")

    monkeypatch.setattr(classifier, "classify_bytes", _boom)
    client = TestClient(
        app,
        headers={"X-API-Key": TEST_API_KEY},
        raise_server_exceptions=False,
    )
    res = client.post(
        "/classify",
        files={"file": ("safe.png", _make_png_bytes(), "image/png")},
    )
    assert res.status_code == 500
    assert "application/json" in res.headers["content-type"]
    assert "RuntimeError" in res.json()["detail"]
