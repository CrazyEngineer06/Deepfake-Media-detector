# Project context

This summary was reconstructed from `PLAYBOOK.md` on 30 December 2026 because the original project brief was not available. If the brief is found, compare it with this file and resolve any differences.

## Goal

A non-commercial portfolio project that estimates whether an image, video or text was generated or manipulated by AI. It returns calibrated scores with uncertainty, an explanation and forensic context. It does not prove manipulation.

## Requirements

- **Modalities:** image, video and text, each analysed separately. Scores from different modalities, or from models answering different questions, are never averaged.
- **Verdict bands:** `likely_authentic`, `inconclusive` and `likely_manipulated`. The interface never says "FAKE" or "PROVEN".
- **Forensics:** EXIF, codec and C2PA data are shown beside the score and never change it.
- **Honest claims:** weak results are reported. Face-swap performance is unmeasured and must not be claimed.
- **Privacy:** uploads are deleted after analysis. Only the hash, scores and report are kept.
- **Hardware:** everything must run on a 4 GB RTX 2050, with CPU fallback.

## Stack

Python 3.12, PyTorch, FastAPI, PostgreSQL, React, Vite, Tailwind, Recharts and Docker Compose.

## Frontend pages

Image, video, text, history, dashboard and methodology.

## Directory layout

Directories are created when the phase that needs them starts.

| Path | Contents | Phase |
|---|---|---|
| `common/` | Settings, device selection, seeding, logging | 1 |
| `backend/` | FastAPI application | 1 |
| `scripts/` | Command-line tools | 1 |
| `tests/` | Automated tests | 1 |
| `data/` | Dataset cards; manifest, deduplication and split code | 1, 2 |
| `experiments/` | Small config and metric files for each run | 1 |
| `configs/` | One YAML file per experiment | 2 |
| `detectors/` | `image/`, `text/` and `video/`: preprocessing, training and inference | 2 to 4 |
| `forensics/` | EXIF, video metadata and C2PA | 5 |
| `frontend/` | React application | 6 |

Datasets and checkpoints live outside the repository, in `DFD_DATA_DIR` and `DFD_MODEL_DIR`.
