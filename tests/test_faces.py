import io
import json

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from detectors.image import face_inference
from detectors.image.face_inference import GeneratedPersonDetector, face_heatmap
from detectors.image.faces import (
    MAX_REGION_SIDE,
    augment_face,
    face_region,
    face_views,
    prepare_region,
    region_box,
)
from detectors.image.model import ImageClassifier
from detectors.image.preprocessing import jpeg_bytes

ARCHITECTURE = "vit_tiny_patch16_224"
FACE = (100.0, 80.0, 90.0, 120.0)


class StubFinder:
    def __init__(self, _folder) -> None:
        self.faces = [FACE]

    def find(self, _image):
        return self.faces


@pytest.fixture
def detector(tmp_path, monkeypatch):
    monkeypatch.setattr(face_inference, "FaceFinder", StubFinder)
    save_file(ImageClassifier(ARCHITECTURE, False).state_dict(), tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps({"architecture": ARCHITECTURE}))
    calibration = {"temperature": 1, "logit_threshold": 5, "authentic_logit_threshold": -5}
    (tmp_path / "calibration.json").write_text(json.dumps(calibration))
    return GeneratedPersonDetector(tmp_path, torch.device("cpu"))


def noise(size=(400, 300)) -> Image.Image:
    pixels = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(pixels)


@pytest.mark.parametrize(
    "face", [FACE, (-20, -10, 200, 260), (350, 250, 60, 60), (0, 0, 400, 300), (390, 0, 80, 80)]
)
def test_region_is_a_square_inside_the_image(face):
    left, top, right, bottom = region_box(face, (400, 300))
    assert right - left == bottom - top > 0
    assert left >= 0 and top >= 0 and right <= 400 and bottom <= 300


def test_large_regions_are_reduced():
    assert face_region(noise((1200, 1200)), (300, 300, 500, 500)).size == (MAX_REGION_SIDE,) * 2


def test_views_and_augmentation_have_the_model_size():
    for side in (40, 130, 448):
        region = noise((side, side))
        assert face_views(region).shape == (5, 224, 224, 3)
        for seed in range(10):
            assert augment_face(region, np.random.default_rng(seed)).shape == (224, 224, 3)


def test_only_non_jpeg_images_get_an_extra_compression_pass():
    image = Image.open(io.BytesIO(jpeg_bytes(noise(), 70))).convert("RGB")
    plain = prepare_region(image, FACE, is_jpeg=True)
    expected = Image.open(io.BytesIO(jpeg_bytes(face_region(image, FACE), 95, 0)))
    assert np.array_equal(np.asarray(plain), np.asarray(expected))
    assert not np.array_equal(np.asarray(plain), prepare_region(image, FACE, is_jpeg=False))


def test_bands_follow_the_thresholds(detector, monkeypatch):
    for logit, band in [(6, "likely_manipulated"), (0, "inconclusive"), (-6, "likely_authentic")]:
        monkeypatch.setattr(detector, "view_logits", lambda _, value=logit: np.full(5, value))
        result = detector.detect(noise())
        low, high = result.band_limits
        assert result.band == band
        assert (result.probability > high, result.probability < low) == (logit > 5, logit < -5)


@pytest.mark.parametrize(
    ("faces", "text"), [([], "No clear face"), ([(10.0, 10.0, 40.0, 50.0)], "smaller than")]
)
def test_no_usable_face_gives_no_verdict(detector, faces, text):
    detector.finder.faces = faces
    result = detector.detect(noise())
    assert (result.band, result.probability, result.heatmap_png) == ("inconclusive", None, None)
    assert text in result.reasons[0]


def test_other_faces_are_mentioned(detector):
    detector.finder.faces = [FACE, (10.0, 10.0, 70.0, 70.0)]
    assert "2 faces" in detector.detect(noise()).reasons[-1]


def test_heatmap_covers_only_the_face_region():
    heatmap = Image.open(
        io.BytesIO(face_heatmap(np.ones((5, 14, 14)), (50, 50, 150, 150), (200, 200)))
    )
    alpha = np.asarray(heatmap)[..., 3]
    assert heatmap.size == (200, 200)
    assert alpha[100, 100] > 0
    assert alpha[10, 10] == 0
