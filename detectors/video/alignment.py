"""Turn a face upright and crop it closely, because the seams of a face swap are at its edge."""

from pathlib import Path

import cv2
import numpy as np

from detectors.image.faces import DETECTION_SIDE, FACE_DETECTOR, MIN_FACE_SCORE

CROP = 224
# Where the eye centre and mouth centre go in the crop. The whole head with a margin fits.
EYES, MOUTH = np.array([0.5, 0.42]), np.array([0.5, 0.68])


class LandmarkFinder:
    """YuNet with its five points: right eye, left eye, nose, right and left mouth corner."""

    def __init__(self, model_dir: Path) -> None:
        cv2.setNumThreads(1)
        path = str(model_dir / FACE_DETECTOR)
        self.detector = cv2.FaceDetectorYN.create(path, "", (320, 320), MIN_FACE_SCORE)

    def find(self, rgb: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """(box, 5 x 2 points) of every clear face, largest first."""
        height, width = rgb.shape[:2]
        scale = min(1.0, DETECTION_SIDE / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        self.detector.setInputSize(size)
        faces = self.detector.detect(small[:, :, ::-1].copy())[1]
        if faces is None:
            return []
        ordered = sorted(faces, key=lambda f: -f[2] * f[3])
        return [(f[:4] / scale, f[4:14].reshape(5, 2) / scale) for f in ordered]


def axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eye centre, the vector from there to the mouth, and the sideways unit vector."""
    eyes, mouth = points[:2].mean(axis=0), points[3:].mean(axis=0)
    down = mouth - eyes
    length = max(1.0, float(np.hypot(*down)))
    return eyes, down, np.array([down[1], -down[0]]) / length


def align(
    rgb: np.ndarray,
    points: np.ndarray,
    zoom: float = 1.0,
    shift: tuple[float, float] = (0.0, 0.0),
    size: int = CROP,
) -> np.ndarray:
    """Upright square crop. zoom above 1 crops closer; shift is a share of the crop side."""
    eyes, down, side = axes(points)
    # The side view of a face has eyes close together, so size comes from eyes to mouth.
    source = np.float32([eyes, eyes + down, eyes + side * np.hypot(*down)])
    distance = (MOUTH - EYES)[1]
    target = np.array([EYES, MOUTH, EYES + [distance, 0]])
    target = ((target - 0.5) * zoom + 0.5 + shift) * size
    matrix = cv2.getAffineTransform(source, np.float32(target))
    shrink = float(np.sqrt(abs(np.linalg.det(matrix[:, :2]))))
    if shrink < 0.7:  # avoid aliasing when a large face becomes small
        rgb = cv2.GaussianBlur(rgb, (0, 0), 0.45 / shrink)
    return cv2.warpAffine(
        rgb, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
