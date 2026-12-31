"""The whole-image detector used by the API: five crops, calibration, band and heatmap."""

import hashlib
import io
import json
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.hashing import jpeg_quality
from detectors.base import Detection
from detectors.image.explain import grad_cam
from detectors.image.model import load_model
from detectors.image.preprocessing import CROP_SIZE, CROPS, ensure_min_side, five_crops, to_rgb
from detectors.image.train import autocast

HEATMAP_SIDE = 256
CROP_DISAGREEMENT = 4.0  # logit spread between crops that is worth a warning
LOW_JPEG_QUALITY = 50

LIMITATIONS = [
    "This is an estimate, not proof that an image is generated or authentic.",
    "Only whole-image generation is assessed. Edited photos and face swaps are not.",
    "Images from newer or unfamiliar generators are often missed.",
    "The heatmap shows what influenced the model, not where an image was changed.",
]

MIN_SHARPNESS = 0.09  # chosen on validation images; see sharpness()


def sharpness(crops: np.ndarray) -> float:
    """Contrast between neighbouring pixels relative to pixels four apart; low means blurred.

    On validation images, 0.09 catches 99.6% of real photos with a strong blur (radius 2) and
    0.4% of undamaged ones, at the cost of about 9% of GLIDE images.
    """
    grey = crops.astype(np.float32).mean(axis=3)

    def contrast(step: int) -> np.ndarray:
        across = (grey[:, :, step:] - grey[:, :, :-step]) ** 2
        down = (grey[:, step:] - grey[:, :-step]) ** 2
        return across.mean(axis=(1, 2)) + down.mean(axis=(1, 2))

    return float(np.median(contrast(1) / (contrast(4) + 1e-3)))


def reasons_not_to_judge(size: tuple[int, int], crops: np.ndarray) -> list[str]:
    """Cases where real photos are often wrongly flagged, so no verdict is given."""
    reasons = []
    if min(size) < CROP_SIZE:  # 32% of real images shrunk to 128 px were flagged
        reasons.append(f"The image is smaller than {CROP_SIZE} pixels, too small to judge.")
    elif sharpness(crops) < MIN_SHARPNESS:  # 76% of strongly blurred real images were flagged
        reasons.append("The image is too blurred or too smooth to judge.")
    return reasons


def assemble_heatmap(cams: np.ndarray, size: tuple[int, int]) -> bytes:
    """Place the crop maps on the full image. Areas the model never saw stay transparent."""
    width, height = size
    scale = min(1.0, HEATMAP_SIDE / max(size))
    canvas = (max(1, round(height * scale)), max(1, round(width * scale)))
    total, seen = np.zeros(canvas), np.zeros(canvas)
    side = max(1, round(CROP_SIZE * scale))
    for cam, (x, y) in zip(cams, CROPS, strict=True):
        left = min(round(round(x * (width - CROP_SIZE)) * scale), max(0, canvas[1] - side))
        top = min(round(round(y * (height - CROP_SIZE)) * scale), max(0, canvas[0] - side))
        tile = Image.fromarray(cam.astype(np.float32)).resize(
            (side, side), Image.Resampling.BILINEAR
        )
        area = np.s_[top : top + side, left : left + side]
        shape = total[area].shape
        total[area] += np.asarray(tile)[: shape[0], : shape[1]]
        seen[area] += 1
    heat = np.clip(total / np.maximum(seen, 1), 0, 1)
    pixels = np.zeros((*canvas, 4), dtype=np.uint8)
    pixels[..., 0] = 255
    pixels[..., 1] = (200 * (1 - heat)).astype(np.uint8)  # yellow is weak, red is strong
    pixels[..., 3] = np.where(seen > 0, 30 + 170 * heat, 0).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, "RGBA").save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


class SyntheticImageDetector:
    """Answers one question: was this whole image generated?"""

    name = "image_synthetic"

    def __init__(self, folder: Path, device: torch.device) -> None:
        calibration = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
        self.temperature = calibration["temperature"]
        self.high = calibration["logit_threshold"]
        self.low = calibration["authentic_logit_threshold"]
        with (folder / "model.safetensors").open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        self.version = f"{folder.name}-{digest[:8]}"
        self.device = device
        self.model = load_model(folder, device)
        self.lock = threading.Lock()  # one GPU job at a time

    def crop_logits(self, crops: torch.Tensor) -> np.ndarray:
        with self.lock, torch.inference_mode(), autocast(self.device):
            return self.model(crops.to(self.device)).float().cpu().numpy()

    def heatmap(self, crops: torch.Tensor, logit: float, size: tuple[int, int]) -> bytes:
        with self.lock:
            sign = torch.full((len(crops),), 1.0 if logit > 0 else -1.0, device=self.device)
            cams = grad_cam(self.model, crops.to(self.device), sign).cpu().numpy()
        return assemble_heatmap(cams, size)

    def detect(self, image: Image.Image) -> Detection:
        quality = jpeg_quality(image)
        rgb = to_rgb(image)
        views = five_crops(rgb)
        crops = torch.from_numpy(views).permute(0, 3, 1, 2)
        logits = self.crop_logits(crops)
        logit = float(logits.mean())

        band = "inconclusive"
        if logit > self.high:
            band = "likely_manipulated"
        elif logit < self.low:
            band = "likely_authentic"

        level, reasons = "low", []
        if band == "inconclusive":
            level = "medium"
            reasons.append("The score is between the two decision thresholds.")
        if float(logits.std()) > CROP_DISAGREEMENT:
            level = "medium"
            reasons.append("Different parts of the image gave clearly different scores.")
        if quality is not None and quality < LOW_JPEG_QUALITY:
            level = "medium"
            reasons.append("The image is heavily compressed.")
        if problems := reasons_not_to_judge(rgb.size, views):
            band, level = "inconclusive", "high"
            reasons += problems

        return Detection(
            model=self.name,
            version=self.version,
            question="whole_image_generated",
            probability=float(1 / (1 + np.exp(-logit / self.temperature))),
            band=band,
            uncertainty=level,
            reasons=reasons,
            heatmap_png=self.heatmap(crops, logit, ensure_min_side(rgb).size),
            band_limits=tuple(
                float(1 / (1 + np.exp(-limit / self.temperature)))
                for limit in (self.low, self.high)
            ),
            limitations=LIMITATIONS,
        )
