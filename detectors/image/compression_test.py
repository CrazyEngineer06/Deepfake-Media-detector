"""Does a trained detector rely on how often an image was compressed?

Usage: uv run python -m detectors.image.compression_test image_synthetic_vit_small
Scores the same validation images with different JPEG histories. A detector that looks at image
content should barely react.
"""

import argparse
import io
import json

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score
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
from detectors.image.train import predict, write_json

EXTRA_QUALITY = 96  # the most common quality among the real images, and nearly lossless


class HistoryDataset(Dataset):
    """Validation images as prepared, with one more JPEG pass, or without the first one."""

    def __init__(self, root, rows: list[dict], history: str) -> None:
        self.root, self.rows, self.history = root, rows, history

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, float]:
        row = self.rows[index]
        path = row["original_path"] if self.history == "original" else row["path"]
        with Image.open(self.root / path) as file:
            image = to_rgb(file)
        if self.history == "extra":
            image = Image.open(io.BytesIO(jpeg_bytes(image, EXTRA_QUALITY)))
        pixels = finalise(crop_at(ensure_min_side(image), 0.5, 0.5), EVAL_QUALITY)
        return torch.from_numpy(pixels.copy()).permute(2, 0, 1), float(row["label"])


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

    rows = load_rows(root, "validation")
    fake = np.array([r["label"] for r in rows]) == 1
    # "original" only differs for generated images: PNG files without the matching JPEG pass.
    logits = {
        history: predict(
            model, DataLoader(HistoryDataset(root, rows, history), 64, num_workers=2), device
        )
        for history in ("prepared", "extra", "original")
    }
    prepared = logits["prepared"]

    def shift(history: str, mask: np.ndarray) -> dict:
        change = logits[history][mask] - prepared[mask]
        flipped = (logits[history][mask] > 0) != (prepared[mask] > 0)
        return {
            "mean_logit_change": round(float(change.mean()), 3),
            "median_logit_change": round(float(np.median(change)), 3),
            "verdicts_changed": round(float(flipped.mean()), 4),
        }

    def auc(real: np.ndarray, generated: np.ndarray) -> float:
        return round(float(roc_auc_score(fake, np.where(fake, generated, real))), 4)

    result = {
        "typical_logit_gap_between_classes": round(
            float(np.median(prepared[fake]) - np.median(prepared[~fake])), 3
        ),
        "real_with_extra_pass": shift("extra", ~fake),
        "generated_with_extra_pass": shift("extra", fake),
        "generated_without_matching_pass": shift("original", fake),
        "roc_auc": {
            "prepared": auc(prepared, prepared),
            "extra_pass_on_both": auc(logits["extra"], logits["extra"]),
            "extra_pass_on_real_only": auc(logits["extra"], prepared),
            "extra_pass_on_generated_only": auc(prepared, logits["extra"]),
            "generated_as_original_png": auc(prepared, logits["original"]),
        },
    }
    write_json(REPO_ROOT / "experiments" / args.name / "compression_test.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
