"""Calibrate a trained image model, then evaluate it on the test splits.

Usage: uv run python -m detectors.image.evaluate image_synthetic_vit_small

Fixed before any test image was scored: five crops averaged as logits, temperature fitted on the
calibration split, and the threshold set for a 1% false positive rate on validation images.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset

from common.config import REPO_ROOT, get_settings
from common.device import select_device
from detectors.image.dataset import load_rows
from detectors.image.model import ImageClassifier
from detectors.image.preprocessing import (
    EVAL_QUALITY,
    crop_at,
    ensure_min_side,
    finalise,
    jpeg_bytes,
    to_rgb,
)
from detectors.image.train import autocast, write_json
from evaluation.metrics import all_metrics, fit_temperature, threshold_at_fpr, with_confidence

CROPS = [(0.5, 0.5), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
TARGET_FPR = 0.01
BIGGAN_SIZE = 128


def five_crops(image: Image.Image) -> torch.Tensor:
    image = ensure_min_side(to_rgb(image))
    crops = np.stack([finalise(crop_at(image, x, y), EVAL_QUALITY) for x, y in CROPS])
    return torch.from_numpy(crops).permute(0, 3, 1, 2)


class FiveCropDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], shrink: bool = False) -> None:
        self.root, self.rows, self.shrink = root, rows, shrink

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.root / self.rows[index]["path"]) as file:
            image = to_rgb(file)
        if self.shrink:  # give real images the size and enlargement that BigGAN images have
            scale = BIGGAN_SIZE / min(image.size)
            size = tuple(max(BIGGAN_SIZE, round(side * scale)) for side in image.size)
            image = image.resize(size, Image.Resampling.LANCZOS)
            image = Image.open(io.BytesIO(jpeg_bytes(image, 96)))
        return five_crops(image)


@torch.inference_mode()
def score(model: ImageClassifier, dataset: FiveCropDataset, device: torch.device) -> np.ndarray:
    model.eval()
    logits = []
    for crops in DataLoader(dataset, batch_size=32, num_workers=4):
        with autocast(device):
            output = model(crops.flatten(0, 1).to(device, non_blocking=True))
        logits.append(output.float().view(-1, len(CROPS)).mean(1).cpu())
    return torch.cat(logits).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    settings = get_settings()
    device = select_device(settings.device)
    root = settings.data_dir / "tiny-genimage"
    folder = settings.model_dir / args.name
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    model = ImageClassifier(config["architecture"], pretrained=False)
    model.load_state_dict(load_file(folder / "model.safetensors"))
    model.to(device)

    splits = ["validation", "calibration", "test_seen", "test_unseen"]
    rows = {split: load_rows(root, split) for split in splits}
    logits = {s: score(model, FiveCropDataset(root, rows[s]), device) for s in splits}
    labels = {s: np.array([r["label"] for r in rows[s]]) for s in splits}
    names = {s: np.array([r["generator"] for r in rows[s]]) for s in splits}
    real_rows = [r for r in rows["test_unseen"] if r["label"] == 0]
    small_real = score(model, FiveCropDataset(root, real_rows, shrink=True), device)

    temperature = fit_temperature(logits["calibration"], labels["calibration"])
    threshold = threshold_at_fpr(logits["validation"][labels["validation"] == 0], TARGET_FPR)
    write_json(
        folder / "calibration.json", {"temperature": temperature, "logit_threshold": threshold}
    )

    def compute(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        return all_metrics(x, y, temperature, threshold)

    seen_x, seen_y = logits["test_seen"], labels["test_seen"]
    x, y, generator = logits["test_unseen"], labels["test_unseen"], names["test_unseen"]
    midjourney = (y == 0) | (generator == "Midjourney")
    biggan = (y == 0) | (generator == "BigGAN")
    big = x[generator == "BigGAN"]
    result = {
        "protocol": {
            "crops": len(CROPS),
            "temperature": round(temperature, 4),
            "logit_threshold": round(threshold, 4),
            "threshold_rule": f"{TARGET_FPR:.0%} false positive rate on validation images",
        },
        "test_seen": with_confidence(compute, seen_x, seen_y),
        "test_unseen_midjourney": with_confidence(compute, x[midjourney], y[midjourney]),
        "test_unseen_biggan": with_confidence(compute, x[biggan], y[biggan]),
        "test_unseen_biggan_vs_equally_small_real": with_confidence(
            compute,
            np.concatenate([small_real, big]),
            np.concatenate([np.zeros(len(small_real), int), np.ones(len(big), int)]),
        ),
        "seen_recall_by_generator": {
            str(g): round(float((seen_x[names["test_seen"] == g] > threshold).mean()), 4)
            for g in np.unique(names["test_seen"][seen_y == 1])
        },
    }
    write_json(REPO_ROOT / "experiments" / args.name / "evaluation.json", result)
    np.savez(folder / "logits.npz", small_real=small_real, **logits)
    for name, metrics in result.items():
        if name.startswith("test"):
            print(name, {k: (v["value"], v["ci95"]) for k, v in metrics.items()})
        else:
            print(name, metrics)


if __name__ == "__main__":
    main()
