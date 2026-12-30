"""Training and evaluation views of the image manifest."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

from detectors.image.preprocessing import (
    CROP_SIZE,
    EVAL_QUALITY,
    TRAIN_QUALITY,
    crop_at,
    ensure_min_side,
    finalise,
    to_rgb,
)


def load_rows(root: Path, split: str) -> list[dict]:
    columns = ["path", "original_path", "label", "generator", "split"]
    rows = pq.read_table(root / "manifest.parquet", columns=columns).to_pylist()
    return [r for r in rows if r["split"] == split]


def augment(image: Image.Image, rng: np.random.Generator) -> np.ndarray:
    """Random view of an image. The same operations apply to real and generated images."""
    if rng.random() < 0.3:
        smallest = max(0.7, CROP_SIZE / min(image.size))
        scale = rng.uniform(smallest, max(1.3, smallest))
        size = tuple(max(CROP_SIZE, round(side * scale)) for side in image.size)
        image = image.resize(size, Image.Resampling.BICUBIC)
    crop = crop_at(image, rng.random(), rng.random())
    if rng.random() < 0.5:
        crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.1:
        crop = crop.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.0)))
    return finalise(crop, int(rng.integers(TRAIN_QUALITY[0], TRAIN_QUALITY[1] + 1)))


class ImageDataset(Dataset):
    """Yields uint8 images (3 x 224 x 224) and labels, where 1 means generated."""

    def __init__(self, root: Path, rows: list[dict], training: bool) -> None:
        self.root, self.rows, self.training = root, rows, training

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, float]:
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as file:
            image = ensure_min_side(to_rgb(file))
        if self.training:
            # Seed from PyTorch, which gives every worker and epoch a different state.
            rng = np.random.default_rng(int(torch.randint(2**62, (1,))))
            pixels = augment(image, rng)
        else:
            pixels = finalise(crop_at(image, 0.5, 0.5), EVAL_QUALITY)
        return torch.from_numpy(pixels.copy()).permute(2, 0, 1), float(row["label"])
