"""Image preparation shared by training, evaluation and the API."""

import io

import numpy as np
from PIL import Image, ImageOps

CROP_SIZE = 224
TRAIN_QUALITY = (60, 95)  # inclusive range for the shared JPEG pass
EVAL_QUALITY = 85
CROPS = [(0.5, 0.5), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]  # centre and corners


def to_rgb(image: Image.Image) -> Image.Image:
    """Apply the camera orientation and drop any transparency channel."""
    return ImageOps.exif_transpose(image).convert("RGB")


def ensure_min_side(image: Image.Image, size: int = CROP_SIZE) -> Image.Image:
    """Enlarge images that are smaller than the crop. Larger images keep their native detail."""
    scale = size / min(image.size)
    if scale <= 1:
        return image
    new_size = tuple(max(size, round(side * scale)) for side in image.size)
    return image.resize(new_size, Image.Resampling.BICUBIC)


def jpeg_bytes(image: Image.Image, quality: int, subsampling: int = 2) -> bytes:
    """Encode as JPEG. Subsampling: 0 is 4:4:4, 1 is 4:2:2 and 2 is 4:2:0."""
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality, subsampling=subsampling)
    return buffer.getvalue()


def crop_at(image: Image.Image, x: float, y: float, size: int = CROP_SIZE) -> Image.Image:
    """Square crop; x and y are positions from 0 to 1 within the available range."""
    left = round(x * (image.width - size))
    top = round(y * (image.height - size))
    return image.crop((left, top, left + size, top + size))


def finalise(crop: Image.Image, quality: int) -> np.ndarray:
    """Last shared step: one JPEG pass, returned as height x width x 3 bytes."""
    return np.asarray(Image.open(io.BytesIO(jpeg_bytes(crop, quality))))


def five_crops(image: Image.Image) -> np.ndarray:
    """The views scored for one image: 5 x height x width x 3 bytes."""
    image = ensure_min_side(to_rgb(image))
    return np.stack([finalise(crop_at(image, x, y), EVAL_QUALITY) for x, y in CROPS])
