"""Safe reading of uploaded images and texts."""

import io
import json
import warnings

from fastapi import Request, UploadFile
from PIL import Image
from starlette.exceptions import HTTPException

FORMATS = ("JPEG", "PNG", "WEBP")
TEXT_TOO_LONG = "The text is too long."


def read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    content = upload.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(413, "The file is too large.")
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


async def read_text(request: Request) -> tuple[str, str | None]:
    """The text and file name, from JSON {"text": "..."} or from an uploaded TXT file."""
    limit = request.app.state.settings.max_text_characters
    kind = request.headers.get("content-type", "").split(";")[0].strip().lower()
    name = None
    if kind == "application/json":
        content = bytearray()
        async for part in request.stream():
            content += part
            if len(content) > 12 * limit + 1000:  # JSON can write one character as 12 bytes
                raise HTTPException(413, TEXT_TOO_LONG)
        try:
            body = json.loads(content)
        except (ValueError, RecursionError) as exc:
            raise HTTPException(422, "The request is not valid JSON.") from exc
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str):
            raise HTTPException(422, 'Send the text as {"text": "..."}.')
    elif kind == "multipart/form-data":
        async with request.form(max_files=1, max_fields=1) as form:
            upload = form.get("file")
            if not hasattr(upload, "file"):
                raise HTTPException(422, "Send the text file in the field named file.")
            name = upload.filename
            content = await upload.read(4 * limit + 4)  # UTF-8 needs at most 4 bytes each
        if len(content) > 4 * limit + 3:
            raise HTTPException(413, TEXT_TOO_LONG)
        try:
            text = bytes(content).decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise HTTPException(415, "Only plain text files in UTF-8 are supported.") from exc
        if "\x00" in text:
            raise HTTPException(415, "Only plain text files in UTF-8 are supported.")
    else:
        raise HTTPException(415, "Send JSON or a plain text file.")
    # Lone surrogates are valid in JSON but cannot be hashed or tokenised.
    text = text.encode("utf-8", "replace").decode("utf-8")
    if len(text) > limit:
        raise HTTPException(413, TEXT_TOO_LONG)
    if not text.strip():
        raise HTTPException(422, "The text is empty.")
    return text, name
