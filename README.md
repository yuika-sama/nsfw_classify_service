# NSFW Image Classification Service

Standalone CPU-based NSFW image moderation microservice extracted from `3d_hunyuan_be_test`, powered by FastAPI and `strangerguardhf/nsfw_image_detection` (SigLIP).

## Features

- **REST API (FastAPI):**
  - `GET /health` — Liveness & model readiness check.
  - `POST /classify` — Upload an image (`file`) and receive JSON with `is_nsfw`, `top_label`, `confidence`, per-class `scores`, and `latency_ms`.
  - `POST /classify-text` — Send JSON `{"text": "..."}` to detect Vietnamese profanity & explicit 18+ erotica using a runtime-decoded base64 lexicon & density engine (`< 2ms`, pushable directly to GitHub).
  - `POST /text-pool` — Protected by `TEXT_POOL_API_KEY` (from `.env`); appends new terms to `app/data/vi_nsfw_lexicon.b64` and hot-reloads in memory.
- **Interactive Demo UI:** Served directly at `GET /` with drag-and-drop upload, image preview, and visual score breakdown.
- **Lightweight Docker:** Multi-stage `python:3.12-slim` image with CPU-only PyTorch and non-root execution.
- **GitHub CI:** Automated `pytest` API tests and Docker image build + smoke test on push/PR.

## Project Structure

```text
nsfw_classify_service/
├── app/
│   ├── __init__.py
│   ├── classifier.py      # SigLIP CPU classifier (lazy/preload, cache recovery)
│   ├── config.py          # Labels, thresholds, env settings
│   ├── main.py            # FastAPI endpoints & static UI serving
│   └── static/
│       └── index.html     # Demo web UI
├── tests/
│   └── test_api.py        # FastAPI TestClient unit tests
├── .github/workflows/
│   └── ci.yml             # GitHub Actions CI
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
├── requirements.txt
└── requirements-dev.txt
```

## Quick Start (Local Python)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt -r requirements-dev.txt

# Run server (lazy-loads model on first /classify request)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser for the Demo UI, or `http://localhost:8000/docs` for Swagger UI.

### Run Tests

```bash
pytest -v
```

## Quick Start (Docker / Docker Compose)

```bash
docker compose up --build
```

- Demo UI: `http://localhost:8000/`
- Health check: `curl http://localhost:8000/health`
- Classify image:
  ```bash
  curl -X POST http://localhost:8000/classify \
    -F "file=@/path/to/image.jpg"
  ```

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `NSFW_MODEL_NAME` | `strangerguardhf/nsfw_image_detection` | Hugging Face image model ID |
| `TEXT_MODEL_NAME` | `vi-nsfw-lexicon-b64-v1` | Vietnamese text NSFW engine identifier |
| `TEXT_TOXIC_THRESHOLD` | `0.50` | Score threshold to flag text as `is_nsfw` |
| `MAX_TEXT_LENGTH` | `20000` | Maximum allowed input text characters |
| `API_SECRET_KEY` | *(unset)* | Secret key in `.env` required by `POST /classify` and `POST /classify-text` (`X-API-Key` or `Authorization: Bearer`) |
| `TEXT_POOL_API_KEY` | *(unset)* | Secret key in `.env` required by `POST /text-pool` |
| `PRELOAD_MODEL` | `false` (`true` in `docker-compose.yml`) | Load models at startup instead of first request |
| `MAX_IMAGE_SIZE_MB` | `20` | Maximum allowed upload size in MB |
| `HF_HOME` | `~/.cache/huggingface` (`/app/.cache/huggingface` in Docker) | Hugging Face cache directory |
