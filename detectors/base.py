"""What the backend needs from a detector. The backend never imports a model directly."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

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
    explanation: dict[str, Any] = field(default_factory=dict)  # details for this modality


class ImageDetector(Protocol):
    name: str
    version: str

    def detect(self, image: Image.Image) -> Detection: ...


class VideoDetector(Protocol):
    name: str
    version: str

    def detect(self, path: Path) -> Detection: ...


class TextDetector(Protocol):
    name: str
    version: str

    def detect(self, text: str) -> Detection: ...
