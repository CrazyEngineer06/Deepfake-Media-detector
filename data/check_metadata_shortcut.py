"""Can real and generated images be told apart from file properties alone?

Usage: uv run python -m data.check_metadata_shortcut
Fits a logistic regression on training images and reports ROC-AUC on validation images, before and
after the shared preprocessing. 0.5 means the file properties reveal nothing.
"""

import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.config import REPO_ROOT, get_settings
from data.hashing import jpeg_quality
from detectors.image.preprocessing import (
    TRAIN_QUALITY,
    crop_at,
    ensure_min_side,
    jpeg_bytes,
    to_rgb,
)

FEATURES = ["width", "height", "file_size", "jpeg_quality"]


def processed_features(path: Path, x: float, y: float, quality: int) -> list[int]:
    with Image.open(path) as image:
        content = jpeg_bytes(crop_at(ensure_min_side(to_rgb(image)), x, y), quality)
    result = Image.open(io.BytesIO(content))
    return [result.width, result.height, len(content), jpeg_quality(result)]


def bootstrap_auc(labels: np.ndarray, scores: np.ndarray, rounds: int = 1000) -> dict:
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(rounds):
        index = rng.integers(len(labels), size=len(labels))
        samples.append(roc_auc_score(labels[index], scores[index]))
    low, high = np.percentile(samples, [2.5, 97.5])
    auc = roc_auc_score(labels, scores)
    return {"roc_auc": round(auc, 3), "ci95": [round(low, 3), round(high, 3)]}


def evaluate(features: np.ndarray, rows: list[dict]) -> dict:
    labels = np.array([r["label"] for r in rows])
    train = np.array([r["split"] == "train" for r in rows])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(features[train], labels[train])
    scores = model.predict_proba(features[~train])[:, 1]
    result = bootstrap_auc(labels[~train], scores)
    generators = np.array([r["generator"] for r in rows])[~train]
    result["by_generator"] = {
        str(g): round(roc_auc_score(labels[~train][m], scores[m]), 3)
        for g in np.unique(generators[labels[~train] == 1])
        for m in [(generators == g) | (labels[~train] == 0)]
    }
    return result


def main() -> None:
    root = get_settings().data_dir / "tiny-genimage"
    rows = pq.read_table(root / "manifest.parquet").to_pylist()
    rows = [r for r in rows if r["split"] in ("train", "validation")]

    def original(row: dict) -> list[int]:
        quality = 0 if row["label"] else row["jpeg_quality"]  # generated originals are PNGs
        return [row["width"], row["height"], row["file_size"], quality]

    rng = np.random.default_rng(0)
    x, y = rng.random((2, len(rows))).tolist()
    qualities = rng.integers(TRAIN_QUALITY[0], TRAIN_QUALITY[1] + 1, len(rows)).tolist()
    paths = [root / r["path"] for r in rows]
    with ProcessPoolExecutor(4) as pool:
        after = list(pool.map(processed_features, paths, x, y, qualities, chunksize=100))
    after = np.array(after, dtype=float)

    result = {
        "features": FEATURES,
        "validation_images": sum(r["split"] == "validation" for r in rows),
        "before": evaluate(np.array([original(r) for r in rows], dtype=float), rows),
        "after": evaluate(after, rows),
        "after_without_file_size": evaluate(np.delete(after, 2, axis=1), rows),
    }
    output = REPO_ROOT / "experiments" / "tiny_genimage" / "metadata_shortcut.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
