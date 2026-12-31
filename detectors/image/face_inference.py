"""The detector for generated people used by the API: main face, five views, band and heatmap."""

import hashlib
import io
import json
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from detectors.base import Detection
from detectors.image.explain import grad_cam
from detectors.image.faces import (
    CORNER_SHARE,
    MIN_FACE_SIDE,
    VIEWS,
    FaceFinder,
    face_views,
    prepare_region,
    region_box,
)
from detectors.image.inference import HEATMAP_SIDE
from detectors.image.model import load_model
from detectors.image.preprocessing import to_rgb
from detectors.image.train import autocast

VIEW_DISAGREEMENT = 4.0  # logit spread between views that is worth a warning
LIMITATIONS = [
    "This is an estimate, not proof that a person is real or generated.",
    "Only the largest clear face is assessed, together with the area around it.",
    "It detects fully generated people. Edited photos and face swaps are not assessed.",
    "People made by newer or unfamiliar generators are often missed.",
    "The heatmap shows what influenced the model, not where an image was changed.",
]


def face_heatmap(cams: np.ndarray, box: tuple[int, int, int, int], size: tuple[int, int]) -> bytes:
    """Average the view maps over the face region. The rest of the image stays transparent."""
    scale = min(1.0, HEATMAP_SIDE / max(size))
    canvas = Image.new("RGBA", tuple(max(1, round(side * scale)) for side in size))
    side = max(8, round((box[2] - box[0]) * scale))
    total, seen = np.zeros((side, side)), np.zeros((side, side))
    for cam, view in zip(cams, VIEWS, strict=True):
        part = side if view is None else round(side * CORNER_SHARE)
        x, y = view or (0.0, 0.0)
        left, top = round(x * (side - part)), round(y * (side - part))
        tile = Image.fromarray(cam.astype(np.float32)).resize(
            (part, part), Image.Resampling.BILINEAR
        )
        area = np.s_[top : top + part, left : left + part]
        total[area] += np.asarray(tile)
        seen[area] += 1
    heat = np.clip(total / seen, 0, 1)
    pixels = np.zeros((side, side, 4), dtype=np.uint8)
    pixels[..., 0] = 255
    pixels[..., 1] = (200 * (1 - heat)).astype(np.uint8)  # yellow is weak, red is strong
    pixels[..., 3] = (30 + 170 * heat).astype(np.uint8)
    canvas.paste(Image.fromarray(pixels, "RGBA"), (round(box[0] * scale), round(box[1] * scale)))
    buffer = io.BytesIO()
    canvas.save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


class GeneratedPersonDetector:
    """Answers one question: was the main person in this image generated?"""

    name = "image_face_generated"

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
        self.finder = FaceFinder(folder.parent)
        self.lock = threading.Lock()  # the GPU and the face finder take one job at a time

    def find_faces(self, image: Image.Image) -> list[tuple[float, float, float, float]]:
        with self.lock:
            return self.finder.find(image)

    def view_logits(self, views: torch.Tensor) -> np.ndarray:
        with self.lock, torch.inference_mode(), autocast(self.device):
            return self.model(views.to(self.device)).float().cpu().numpy()

    def no_verdict(self, reason: str) -> Detection:
        return Detection(
            model=self.name,
            version=self.version,
            question="person_generated",
            probability=None,
            band="inconclusive",
            uncertainty="high",
            reasons=[reason],
            limitations=LIMITATIONS,
        )

    def detect(self, image: Image.Image) -> Detection:
        is_jpeg = image.format == "JPEG"
        rgb = to_rgb(image)
        faces = self.find_faces(rgb)
        if not faces:
            return self.no_verdict("No clear face was found. This detector only judges people.")
        if max(faces[0][2:]) < MIN_FACE_SIDE:
            return self.no_verdict(
                f"The largest face is smaller than {MIN_FACE_SIDE} pixels, too small to judge."
            )
        region = prepare_region(rgb, faces[0], is_jpeg)
        views = torch.from_numpy(face_views(region)).permute(0, 3, 1, 2)
        logits = self.view_logits(views)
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
        if float(logits.std()) > VIEW_DISAGREEMENT:
            level = "medium"
            reasons.append("Different parts of the face gave clearly different scores.")
        if len(faces) > 1:
            reasons.append(f"{len(faces)} faces were found. Only the largest was judged.")

        with self.lock:
            sign = torch.full((len(views),), 1.0 if logit > 0 else -1.0, device=self.device)
            cams = grad_cam(self.model, views.to(self.device), sign).cpu().numpy()
        return Detection(
            model=self.name,
            version=self.version,
            question="person_generated",
            probability=float(1 / (1 + np.exp(-logit / self.temperature))),
            band=band,
            uncertainty=level,
            reasons=reasons,
            heatmap_png=face_heatmap(cams, region_box(faces[0], rgb.size), rgb.size),
            band_limits=tuple(
                float(1 / (1 + np.exp(-limit / self.temperature)))
                for limit in (self.low, self.high)
            ),
            limitations=LIMITATIONS,
        )
