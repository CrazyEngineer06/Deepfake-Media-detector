"""How damage changes the generated-face model's verdicts, on validation faces.

Usage: uv run python -m detectors.image.face_robustness image_face_generated_vit_small
"""

import argparse
import io
import json

import numpy as np
import torch
from PIL import Image, ImageFilter

from common.config import REPO_ROOT, get_settings
from common.device import select_device
from detectors.image.evaluate_faces import FaceViewDataset, bands, score
from detectors.image.faces import face_views
from detectors.image.model import load_model
from detectors.image.preprocessing import jpeg_bytes
from detectors.image.train import write_json
from detectors.image.train_faces import in_calibration, load_files

PER_CLASS = 300
KINDS = ["none", "jpeg_40", "resize_0.5", "resize_0.25", "blur_1", "blur_2", "social"]


def shrink(region: Image.Image, share: float) -> Image.Image:
    side = max(32, round(region.width * share))
    return region.resize((side, side), Image.Resampling.LANCZOS)


def recompress(region: Image.Image, quality: int) -> Image.Image:
    return Image.open(io.BytesIO(jpeg_bytes(region, quality))).convert("RGB")


def damage(region: Image.Image, kind: str) -> Image.Image:
    name, _, amount = kind.partition("_")
    if name == "blur":  # relative to a 224-pixel face region, the size the model sees
        return region.filter(ImageFilter.GaussianBlur(float(amount) * region.width / 224))
    if name == "resize":
        return shrink(region, float(amount))
    if name == "jpeg":
        return recompress(region, int(amount))
    if name == "social":  # shrunk and compressed, as by a messaging app
        return recompress(shrink(region, 0.5), 60)
    return region


class DamagedFaces(FaceViewDataset):
    """Every row with every kind of damage, one kind after the other."""

    def __len__(self) -> int:
        return len(self.rows) * len(KINDS)

    def __getitem__(self, index: int) -> torch.Tensor:
        kind, row = divmod(index, len(self.rows))
        with Image.open(self.root / self.rows[row]["path"]) as file:
            region = damage(file.convert("RGB"), KINDS[kind])
        return torch.from_numpy(face_views(region)).permute(0, 3, 1, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    settings = get_settings()
    device = select_device(settings.device)
    root, folder = settings.data_dir / "openfake", settings.model_dir / args.name
    limits = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    low, high = limits["authentic_logit_threshold"], limits["logit_threshold"]
    rows = [r for f in load_files(root, "core_validation").values() for r in f]
    rows = [r for r in rows if not in_calibration(r)]
    rows = [r for label in (0, 1) for r in [r for r in rows if r["label"] == label][:PER_CLASS]]
    labels = np.array([r["label"] for r in rows])
    model = load_model(folder, device)
    every = score(model, root, rows, device, DamagedFaces(root, rows))
    result = {}
    for kind, logits in zip(KINDS, every.reshape(len(KINDS), -1), strict=True):
        result[kind] = {
            "real": bands(logits[labels == 0], low, high),
            "generated": bands(logits[labels == 1], low, high),
        }
        print(kind, json.dumps(result[kind]), flush=True)
    write_json(REPO_ROOT / "experiments" / args.name / "robustness.json", result)


if __name__ == "__main__":
    main()
