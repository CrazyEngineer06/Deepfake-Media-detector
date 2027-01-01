"""The video detector used by the API: faces over time, one result and a timeline."""

import hashlib
import json
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from data.extract_lav_df import RATE, SIDE, ZOOM
from detectors.base import Detection
from detectors.image.model import load_model
from detectors.video.alignment import CROP, LandmarkFinder, align
from detectors.video.evaluate_lavdf import COMBINE
from detectors.video.frames import VideoError, sample_frames
from detectors.video.lavdf import NATURAL
from detectors.video.temporal import TemporalHead, combine

MIN_FACE_SIDE = 64
MIN_FACES = 12  # about one second with a visible face
BATCH = 64
LIMITATIONS = [
    "This is an estimate, not proof that a video is real or fake.",
    "It was tested on videos in which the lips were altered for a short time. It has not been "
    "tested on face-swap videos, and a face that is altered all the time is easier to miss.",
    "Only the picture is checked. A faked voice is not detected.",
    "Only the largest face in each frame is checked.",
    "Videos in which AI made the whole person or scene are not covered.",
]


def model_crop(frame: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The same crop as in training and testing: a stored 256 px face, cut to the centre."""
    face = align(frame, points, ZOOM, size=SIDE)
    edge = round((SIDE - NATURAL) / 2)
    side = round(NATURAL)
    return cv2.resize(face[edge : edge + side, edge : edge + side], (CROP, CROP))


class AlteredFaceVideoDetector:
    """Answers one question: was the face in this video altered at some moment?"""

    name = "video_face"

    def __init__(self, folder: Path, device: torch.device) -> None:
        calibration = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
        self.temperature, self.bias = calibration["temperature"], calibration["bias"]
        self.high = calibration["logit_threshold"]
        self.by_length = sorted(
            (float(k), v) for k, v in calibration["logit_threshold_by_seconds"].items()
        )
        self.low = calibration["authentic_logit_threshold"]
        self.step, self.combine = calibration["step"], COMBINE[calibration["combine"]]
        # With a temporal model, the folder holds only that and names its frame model.
        self.parts = calibration.get("parts")
        self.frame_low = calibration.get("authentic_frame_limit", np.inf)
        frame_folder = folder.parent / calibration.get("frame_model", folder.name)
        files, self.head = [frame_folder / "model.safetensors"], None
        if self.parts:
            files.append(folder / "temporal.safetensors")
            self.head = TemporalHead("gru", calibration["width"]).to(device).eval()
            self.head.load_state_dict(load_file(files[-1]))
        digest = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
        self.version = f"{folder.name}-{digest[:8]}"
        self.device = device
        self.model = load_model(frame_folder, device)
        self.finder = LandmarkFinder(folder.parent)
        self.lock = threading.Lock()

    def limit(self, seconds: float) -> float:
        """Longer videos need stronger signs, because they have more chances of a false alarm."""
        for longest, limit in self.by_length:
            if seconds <= longest:
                return max(self.high, limit)
        return max(self.high, self.by_length[-1][1])

    def probability(self, logit: float) -> float:
        return float(1 / (1 + np.exp(-(logit - self.bias) / self.temperature)))

    def score(self, crops: list[np.ndarray]) -> np.ndarray:
        """Features and logit of each crop, side by side."""
        batch = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(self.device)
        cuda = self.device.type == "cuda"
        with (
            self.lock,
            torch.inference_mode(),
            torch.autocast(self.device.type, torch.bfloat16, enabled=cuda),
        ):
            backbone = self.model.backbone
            images = (batch.float() - self.model.mean) / self.model.std
            features = backbone.forward_head(backbone.forward_features(images), pre_logits=True)
            logits = backbone.get_classifier()(features)
            return torch.cat([features, logits], 1).float().cpu().numpy()

    def in_context(self, scored: np.ndarray) -> np.ndarray:
        """Judge each frame together with the frames around it."""
        frame = scored[:, -1]
        if self.head is None:
            return frame
        x = torch.from_numpy(scored).to(self.device)[None]
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=self.device)
        with self.lock, torch.inference_mode():
            temporal = self.head(x, mask)[0].float().cpu().numpy()
        return combine(frame, temporal, self.parts)

    def detect(self, path: Path) -> Detection:
        times, crops, scored, last = [], [], [], 0.0
        small = 0
        for time, frame in sample_frames(path, RATE / self.step):
            last = time
            faces = self.finder.find(frame)
            if not faces:
                continue
            if max(faces[0][0][2:]) < MIN_FACE_SIDE:
                small += 1
                continue
            times.append(time)
            crops.append(model_crop(frame, faces[0][1]))
            if len(crops) == BATCH:
                scored.append(self.score(crops))
                crops = []
        if crops:
            scored.append(self.score(crops))
        logits = self.in_context(np.concatenate(scored)) if scored else np.empty(0)
        seen = len(times)
        explanation = {
            "seconds": round(last, 2),
            "frames_per_second": RATE / self.step,
            "timeline": [
                {"time": round(t, 2), "probability": round(self.probability(x), 4)}
                for t, x in zip(times, logits, strict=True)
            ],
        }

        def result(**values) -> Detection:
            return Detection(
                model=self.name,
                version=self.version,
                question="face_altered",
                explanation=explanation,
                limitations=LIMITATIONS,
                **values,
            )

        if seen * self.step < MIN_FACES:
            reason = "No clear face is visible for at least one second."
            if small > seen:
                reason = f"The face is smaller than {MIN_FACE_SIDE} pixels, too small to judge."
            return result(
                probability=None, band="inconclusive", uncertainty="high", reasons=[reason]
            )
        logit = float(self.combine(logits))
        if max(s[:, -1].max() for s in scored) >= self.frame_low:
            logit = max(logit, self.low)  # not calm enough for "no signs of altering"
        band = "inconclusive"
        high = self.limit(last)
        if logit > high:
            band = "likely_manipulated"
        elif logit < self.low:
            band = "likely_authentic"
        level, reasons = "low", []
        if band == "inconclusive":
            level = "medium"
            reasons.append("The score is between the two decision limits.")
        wanted = last * RATE / self.step
        if seen < 0.5 * wanted:
            level = "medium"
            reasons.append("A clear face is visible in less than half of the video.")
        return result(
            probability=self.probability(logit),
            band=band,
            uncertainty=level,
            reasons=reasons,
            band_limits=(self.probability(self.low), self.probability(high)),
        )


__all__ = ["AlteredFaceVideoDetector", "VideoError"]
