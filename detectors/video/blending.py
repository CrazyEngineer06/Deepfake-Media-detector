"""Self-blended images: training fakes made from one real face.

A face swap pastes one face onto another picture. Colour, sharpness and position never match
perfectly, which leaves traces around the edge. Here a real face is copied, one copy is changed
slightly, and the copies are blended through a soft mask, which leaves the same kind of traces.

Our own version of the idea in Shiohara and Yamasaki, "Detecting Deepfakes with Self-Blended
Images", CVPR 2022. No code was taken from the authors.
"""

import cv2
import numpy as np

from detectors.video.alignment import CROP, align, axes

SHAPES = {"face": 0.55, "lower": 0.2, "mouth": 0.15, "eyes": 0.1}


def oval(points: np.ndarray, shape: str) -> tuple[np.ndarray, float, float]:
    """Centre, half width and half height of the replaced area."""
    eyes, down, _ = axes(points)
    height = max(float(np.hypot(*down)), 1.0)
    width = max(float(np.hypot(*(points[1] - points[0]))), 0.7 * height)
    along, half_width, half_height = {
        "face": (0.45, 1.05 * width, 1.2 * height),
        "lower": (0.95, 0.9 * width, 0.75 * height),
        "mouth": (1.0, 0.62 * width, 0.42 * height),
        "eyes": (0.0, 1.0 * width, 0.42 * height),
    }[shape]
    return eyes + along * down, half_width, half_height


def soft_mask(
    points: np.ndarray, size: tuple[int, int], rng: np.random.Generator
) -> tuple[np.ndarray, str]:
    """A soft, slightly irregular area over the face, with values from 0 to 1."""
    shape = str(rng.choice(list(SHAPES), p=list(SHAPES.values())))
    centre, half_width, half_height = oval(points, shape)
    _, down, side = axes(points)
    down = down / max(1.0, float(np.hypot(*down)))
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    radius = np.ones_like(angles) * rng.uniform(0.85, 1.1)
    for wave in range(1, 6):  # a wavy edge, different every time
        radius += rng.normal(0, 0.05 / wave**0.5) * np.cos(wave * angles + rng.uniform(0, 6.3))
    # An exponent above 1 makes the oval squarer, like the outline of a jaw.
    power = 2 / rng.uniform(2.0, 3.2)
    x = np.sign(np.cos(angles)) * np.abs(np.cos(angles)) ** power * half_width * radius
    y = np.sign(np.sin(angles)) * np.abs(np.sin(angles)) ** power * half_height * radius
    outline = centre + x[:, None] * side + y[:, None] * down
    mask = np.zeros((size[1], size[0]), np.float32)
    cv2.fillPoly(mask, [np.round(outline).astype(np.int32)], 1.0)
    smallest = min(half_width, half_height)
    mask = cv2.GaussianBlur(mask, (0, 0), max(0.6, smallest * rng.uniform(0.02, 0.2)))
    return mask, shape


def change(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small differences in colour and sharpness, as between two source pictures."""
    out = rgb.astype(np.float32)
    out += rng.uniform(-14, 14, 3).astype(np.float32)
    out = (out - out.mean()) * rng.uniform(0.88, 1.12) + out.mean() * rng.uniform(0.92, 1.08)
    if rng.random() < 0.5:
        hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        hsv = hsv.astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-5, 5)) % 180
        hsv[..., 1] *= rng.uniform(0.75, 1.25)
        hsv = np.clip(hsv, 0, [179, 255, 255]).astype(np.uint8)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)
    if rng.random() < 0.6:
        height, width = out.shape[:2]
        scale = rng.uniform(0.35, 0.85)
        small = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    else:
        out += rng.uniform(0.2, 1.0) * (out - cv2.GaussianBlur(out, (0, 0), rng.uniform(1, 2)))
    return np.clip(out, 0, 255).astype(np.uint8)


def self_blend(
    rgb: np.ndarray, points: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(real, fake, mask) from one real picture.

    The changed copy is the background as often as it is the face, so changed colours or
    sharpness alone do not reveal a fake.
    """
    source, target = rgb, rgb
    if rng.random() < 0.5:
        source = change(rgb, rng)
    else:
        target = change(rgb, rng)
    mask, _ = soft_mask(points, (rgb.shape[1], rgb.shape[0]), rng)
    face = max(float(np.hypot(*axes(points)[1])), 1.0)
    moved = cv2.getRotationMatrix2D(
        tuple(points[2].tolist()), rng.uniform(-3, 3), rng.uniform(0.95, 1.05)
    )
    moved[:, 2] += rng.uniform(-0.07, 0.07, 2) * face
    size = (rgb.shape[1], rgb.shape[0])
    source = cv2.warpAffine(source, moved, size, borderMode=cv2.BORDER_REFLECT_101)
    strength = rng.choice([0.6, 0.8, 1.0, 1.0, 1.0])
    weight = (mask * strength)[..., None]
    fake = source.astype(np.float32) * weight + target.astype(np.float32) * (1 - weight)
    return target, np.round(fake).astype(np.uint8), mask


def damage(crop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """What cameras, video compression and websites do."""
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    if rng.random() < 0.4:
        gain = rng.uniform(0.75, 1.25, 1) * rng.uniform(0.95, 1.05, 3)
        crop = np.clip(crop * gain + rng.uniform(-12, 12), 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        side = int(rng.integers(90, crop.shape[0]))
        small = cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
        crop = cv2.resize(small, crop.shape[:2], interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.15:
        crop = cv2.GaussianBlur(crop, (0, 0), rng.uniform(0.3, 1.2))
    if rng.random() < 0.8:
        crop = compress(crop, int(rng.integers(35, 100)))
    return np.ascontiguousarray(crop)


def compress(rgb: np.ndarray, quality: int) -> np.ndarray:
    data = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.imdecode(data, cv2.IMREAD_COLOR)[:, :, ::-1]


def training_pair(rgb: np.ndarray, points: np.ndarray, seed) -> tuple[np.ndarray, np.ndarray]:
    """A real and a fake crop of the same face, cropped and damaged in exactly the same way."""
    rng = np.random.default_rng(seed)
    real, fake, _ = self_blend(rgb, points, rng)
    zoom, shift = rng.uniform(0.85, 1.2), tuple(rng.uniform(-0.05, 0.05, 2))
    later = int(rng.integers(2**62))
    return tuple(
        damage(align(image, points, zoom, shift, CROP), np.random.default_rng(later))
        for image in (real, fake)
    )


def clean_pair(rgb: np.ndarray, points: np.ndarray, seed) -> tuple[np.ndarray, np.ndarray]:
    """Like training_pair without random damage, so that damage can be tested separately."""
    real, fake, _ = self_blend(rgb, points, np.random.default_rng(seed))
    return align(real, points), align(fake, points)
