"""Safe reading of uploaded images."""

import io
import warnings

from fastapi import UploadFile
from PIL import Image
from starlette.exceptions import HTTPException

FORMATS = ("JPEG", "PNG", "WEBP")


def read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    content = upload.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(413, "The image file is too large.")
    if not content:
        raise HTTPException(422, "The file is empty.")
    return content


def open_image(content: bytes, max_pixels: int) -> Image.Image:
    """Identify the image from its content, check its size, then decode it."""
    try:
        with warnings.catch_warnings():
            # Our own limit below replaces Pillow's warning; its hard limit still applies.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(content), formats=FORMATS)
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "The image has too many pixels.") from exc
    except Exception as exc:
        raise HTTPException(415, "Only JPEG, PNG and WebP images are supported.") from exc
    # The size comes from the header, so nothing large has been decoded yet.
    if image.width * image.height > max_pixels:
        raise HTTPException(413, "The image has too many pixels.")
    if getattr(image, "n_frames", 1) > 1:
        raise HTTPException(422, "Animated images are not supported.")
    try:
        image.load()
    except Exception as exc:
        raise HTTPException(422, "The image is damaged and cannot be read.") from exc
    return image
