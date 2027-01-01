"""Read a video safely: check it first, then decode a fixed number of frames per second."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FRAMES_PER_SECOND = 12.5
MAX_SECONDS = 30.0  # longer videos give too many false alarms, see the README
MAX_PIXELS = 3840 * 2160
MAX_SOURCE_RATE = 240.0


class VideoError(ValueError):
    """The video cannot be analysed. The message can be shown to the user."""


@dataclass
class VideoInfo:
    width: int
    height: int
    rate: float
    seconds: float


def check(capture: cv2.VideoCapture, max_seconds: float) -> VideoInfo:
    if not capture.isOpened():
        raise VideoError("The file is not a video that can be read.")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rate = capture.get(cv2.CAP_PROP_FPS)
    count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if width <= 0 or height <= 0 or not 0 < rate <= MAX_SOURCE_RATE:
        raise VideoError("The video has no usable picture or frame rate.")
    if width * height > MAX_PIXELS:
        raise VideoError("The video is larger than 4K.")
    if count / rate > max_seconds + 0.5:
        raise VideoError(f"The video is longer than {max_seconds:.0f} seconds.")
    return VideoInfo(width, height, rate, max(0.0, count / rate))


def sample_frames(
    path: Path, per_second: float = FRAMES_PER_SECOND, max_seconds: float = MAX_SECONDS
) -> Iterator[tuple[float, np.ndarray]]:
    """(time in seconds, RGB frame), one at a time, so that memory use stays small.

    The length written in a file can be wrong, so the limit also applies to decoded frames.
    """
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        info = check(capture, max_seconds)
        index, wanted = 0, 0.0
        while capture.grab():
            time = index / info.rate
            if time > max_seconds + 0.5:
                raise VideoError(f"The video is longer than {max_seconds:.0f} seconds.")
            if time + 0.5 / info.rate >= wanted:
                ok, frame = capture.retrieve()
                if ok:
                    yield time, frame[:, :, ::-1].copy()
                wanted += 1 / per_second
            index += 1
        if index == 0:
            raise VideoError("The video has no frames that can be read.")
    finally:
        capture.release()
