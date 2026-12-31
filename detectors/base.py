"""What the backend needs from a detector. The backend never imports a model directly."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

from PIL import Image

Band = Literal["likely_authentic", "inconclusive", "likely_manipulated"]


@dataclass
class Detection:
    model: str
    version: str
    question: str
    probability: float | None  # None when the model was not run
    band: Band
    uncertainty: Literal["low", "medium", "high"]
    reasons: list[str] = field(default_factory=list)
    heatmap_png: bytes | None = None
    band_limits: tuple[float, float] | None = None  # probabilities where the bands change
    limitations: list[str] = field(default_factory=list)


class ImageDetector(Protocol):
    name: str
    version: str

    def detect(self, image: Image.Image) -> Detection: ...
