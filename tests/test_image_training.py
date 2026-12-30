import numpy as np
import pytest
import torch
from PIL import Image

from detectors.image.dataset import ImageDataset, augment
from detectors.image.model import ImageClassifier


@pytest.mark.parametrize("size", [(224, 224), (256, 256), (500, 375)])
def test_augmented_views_always_have_the_model_input_size(size):
    image = Image.new("RGB", size)
    for seed in range(30):
        assert augment(image, np.random.default_rng(seed)).shape == (224, 224, 3)


def test_evaluation_views_are_repeatable(tmp_path):
    noise = np.random.default_rng(0).integers(0, 256, (300, 400, 3), dtype=np.uint8)
    Image.fromarray(noise).save(tmp_path / "a.png")
    dataset = ImageDataset(tmp_path, [{"path": "a.png", "label": 1}], training=False)
    (first, label), (second, _) = dataset[0], dataset[0]
    assert first.shape == (3, 224, 224)
    assert first.dtype == torch.uint8
    assert torch.equal(first, second)
    assert label == 1.0


def test_only_the_head_trains_when_the_backbone_is_frozen():
    model = ImageClassifier("efficientnet_b0", pretrained=False)
    model.freeze_backbone(True)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable == ["backbone.classifier.weight", "backbone.classifier.bias"]
    model.freeze_backbone(False)
    assert all(p.requires_grad for p in model.parameters())
    assert model(torch.zeros(2, 3, 224, 224, dtype=torch.uint8)).shape == (2,)


@pytest.mark.parametrize("architecture", ["vit_small_patch16_224", "efficientnet_b0"])
def test_untrained_head_starts_small(architecture):
    head = ImageClassifier(architecture, pretrained=False).backbone.get_classifier()
    assert head.weight.abs().max() < 0.1
    assert head.bias.item() == 0
