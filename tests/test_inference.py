import io
import json

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter
from safetensors.torch import save_file

from detectors.image.explain import grad_cam
from detectors.image.inference import SyntheticImageDetector, assemble_heatmap
from detectors.image.model import ImageClassifier

ARCHITECTURE = "vit_tiny_patch16_224"


@pytest.fixture(scope="module")
def detector(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    torch.manual_seed(0)
    save_file(ImageClassifier(ARCHITECTURE, False).state_dict(), folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps({"architecture": ARCHITECTURE}))
    calibration = {"temperature": 1, "logit_threshold": 5, "authentic_logit_threshold": -5}
    (folder / "calibration.json").write_text(json.dumps(calibration))
    return SyntheticImageDetector(folder, torch.device("cpu"))


def detailed_image(size: tuple[int, int]) -> Image.Image:
    """Coarse shapes plus fine grain, like a sharp photo."""
    rng = np.random.default_rng(0)
    shapes = Image.fromarray(rng.integers(0, 256, (12, 12, 3), dtype=np.uint8))
    grain = Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
    return Image.blend(shapes.resize(size, Image.Resampling.BICUBIC), grain, 0.3)


def test_bands_follow_the_thresholds(detector, monkeypatch):
    image = detailed_image((300, 250))
    for logit, band in [(6, "likely_manipulated"), (0, "inconclusive"), (-6, "likely_authentic")]:
        monkeypatch.setattr(detector, "crop_logits", lambda _, value=logit: np.full(5, value))
        assert detector.detect(image).band == band


def test_small_images_are_always_inconclusive(detector, monkeypatch):
    monkeypatch.setattr(detector, "crop_logits", lambda _: np.full(5, 9.0))
    result = detector.detect(Image.new("RGB", (223, 600)))
    assert (result.band, result.uncertainty) == ("inconclusive", "high")
    assert "smaller than 224" in result.reasons[-1]


@pytest.mark.parametrize("size", [(224, 224), (100, 60), (3000, 230), (640, 1000)])
def test_heatmap_matches_the_image_shape(detector, size):
    result = detector.detect(Image.new("RGB", size, "green"))
    heatmap = Image.open(io.BytesIO(result.heatmap_png))
    assert heatmap.mode == "RGBA"
    assert heatmap.width / heatmap.height == pytest.approx(size[0] / size[1], rel=0.05)


def test_areas_the_model_did_not_see_are_transparent():
    heatmap = Image.open(io.BytesIO(assemble_heatmap(np.ones((5, 14, 14)), (2240, 2240))))
    alpha = np.asarray(heatmap)[..., 3]
    assert alpha[0, 0] > 0
    assert alpha[0, heatmap.width // 2] == 0


def test_grad_cam_is_normalised_and_leaves_no_gradients(detector):
    images = torch.randint(0, 256, (2, 3, 224, 224), dtype=torch.uint8)
    cam = grad_cam(detector.model, images, torch.ones(2))
    assert cam.shape == (2, 14, 14)
    assert cam.min() >= 0
    assert cam.max() <= 1
    assert all(p.grad is None for p in detector.model.parameters())


def test_blurred_images_are_always_inconclusive(detector, monkeypatch):
    monkeypatch.setattr(detector, "crop_logits", lambda _: np.full(5, 9.0))
    sharp = detailed_image((300, 300))
    assert detector.detect(sharp).band == "likely_manipulated"
    result = detector.detect(sharp.filter(ImageFilter.GaussianBlur(3)))
    assert (result.band, result.uncertainty) == ("inconclusive", "high")
    assert "blurred" in result.reasons[-1]
