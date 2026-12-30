# Multimodal Deepfake Detection & Digital Forensics Engine

A non-commercial portfolio project that estimates whether an image, video or text was generated or manipulated by AI. The estimate is not proof.

**Status:** Phase 1 (foundation). There are no detection models yet. See [PLAYBOOK.md](PLAYBOOK.md) for the plan and [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for the requirements.

## Setup

You need [uv](https://docs.astral.sh/uv/) and Docker. An NVIDIA GPU is optional.

1. Copy `.env.example` to `.env` and set `DFD_DB_PASSWORD`.
2. Install the environment. The first run downloads about 2.5 GB:

   ```
   uv sync
   ```

3. Start PostgreSQL and the API:

   ```
   docker compose up -d --wait
   uv run uvicorn backend.main:app
   ```

4. Open <http://127.0.0.1:8000/api/v1/health>, or <http://127.0.0.1:8000/docs> for the API documentation.

## Checks

```
uv run ruff check .
uv run pytest
uv run python -m scripts.gpu_smoke_test --device cuda --batch-size 16
```

The smoke test trains on random data. It checks speed and memory, not accuracy.

## Data

Datasets are never committed or redistributed. Their sources, licences and known biases are in [data/cards/](data/cards/).
