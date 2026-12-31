"""Find the main face in an image and prepare it for the face model."""

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

from detectors.image.preprocessing import CROP_SIZE, EVAL_QUALITY, finalise, jpeg_bytes

FACE_DETECTOR = Path("yunet") / "face_detection_yunet_2023mar.onnx"  # inside the model folder
DETECTION_SIDE = 640
MIN_FACE_SCORE = 0.85
MIN_FACE_SIDE = 64
REGION_SCALE = 2.0  # region side relative to the face, so hair, ears and neck are included
MAX_REGION_SIDE = 448
CORNER_SHARE = 0.7
VIEWS = [None, (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]  # whole region, then corners


class FaceFinder:
    def __init__(self, model_dir: Path) -> None:
        cv2.setNumThreads(1)
        path = str(model_dir / FACE_DETECTOR)
        self.detector = cv2.FaceDetectorYN.create(path, "", (320, 320), MIN_FACE_SCORE)

    def find(self, image: Image.Image) -> list[tuple[float, float, float, float]]:
        """Boxes (left, top, width, height) of all clear faces, largest first."""
        scale = min(1.0, DETECTION_SIDE / max(image.size))
        size = tuple(max(1, round(side * scale)) for side in image.size)
        small = np.asarray(image.resize(size, Image.Resampling.BILINEAR))[:, :, ::-1]
        self.detector.setInputSize(size)
        faces = self.detector.detect(np.ascontiguousarray(small))[1]
        if faces is None:
            return []
        ordered = sorted(faces, key=lambda f: -f[2] * f[3])
        return [tuple(float(value) for value in face[:4] / scale) for face in ordered]


def region_box(
    face: tuple[float, float, float, float], size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Square around the face, moved or shrunk so that it stays inside the image."""
    left, top, width, height = face
    side = int(min(max(width, height) * REGION_SCALE, *size))
    x = int(np.clip(left + width / 2 - side / 2, 0, size[0] - side))
    y = int(np.clip(top + height / 2 - side / 2, 0, size[1] - side))
    return x, y, x + side, y + side


def face_region(image: Image.Image, face: tuple[float, float, float, float]) -> Image.Image:
    region = image.crop(region_box(face, image.size))
    if region.width > MAX_REGION_SIDE:
        region = region.resize((MAX_REGION_SIDE,) * 2, Image.Resampling.LANCZOS)
    return region


def prepare_region(
    image: Image.Image,
    face: tuple[float, float, float, float],
    is_jpeg: bool,
    quality: int = 88,
) -> Image.Image:
    """The face region, with the same compression history for every file type.

    Other formats get one JPEG pass first, so that a missing JPEG history is not a giveaway.
    """
    if not is_jpeg:
        image = Image.open(io.BytesIO(jpeg_bytes(image, quality))).convert("RGB")
    region = face_region(image, face)
    return Image.open(io.BytesIO(jpeg_bytes(region, 95, 0))).convert("RGB")


def sub_square(region: Image.Image, share: float, x: float, y: float) -> Image.Image:
    side = round(region.width * share)
    left, top = round(x * (region.width - side)), round(y * (region.width - side))
    return region.crop((left, top, left + side, top + side))


def face_views(region: Image.Image) -> np.ndarray:
    """The views scored for one face: 5 x height x width x 3 bytes."""
    views = [region if v is None else sub_square(region, CORNER_SHARE, *v) for v in VIEWS]
    size = (CROP_SIZE, CROP_SIZE)
    views = [v.resize(size, Image.Resampling.BICUBIC) for v in views]
    return np.stack([finalise(v, EVAL_QUALITY) for v in views])


def augment_face(region: Image.Image, rng: np.random.Generator) -> np.ndarray:
    """Random view with the damage that websites cause. Same for both classes."""
    filters = [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]
    view = sub_square(region, float(rng.uniform(0.4, 1.0) ** 0.5), rng.random(), rng.random())
    if rng.random() < 0.5:  # a smaller copy, as shared on websites
        side = int(rng.integers(112, max(113, view.width + 1)))
        view = view.resize((side, side), filters[rng.integers(3)])
        if rng.random() < 0.6:
            view = Image.open(io.BytesIO(jpeg_bytes(view, int(rng.integers(50, 96)))))
    view = view.resize((CROP_SIZE, CROP_SIZE), filters[rng.integers(3)])
    if rng.random() < 0.5:
        view = view.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.15:
        view = view.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.5)))
    return finalise(view, int(rng.integers(50, 96)))
