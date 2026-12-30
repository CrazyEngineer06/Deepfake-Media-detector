"""Image classifier: a pretrained backbone with one output logit."""

import json
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from torch import nn


class ImageClassifier(nn.Module):
    """Takes uint8 images and applies the normalisation its backbone expects."""

    def __init__(self, architecture: str, pretrained: bool) -> None:
        super().__init__()
        self.backbone = timm.create_model(architecture, pretrained=pretrained, num_classes=1)
        # timm starts EfficientNet's head about 30 times larger than ViT's when there is one output,
        # which gives extreme first predictions. Start every architecture with the same small head.
        head = self.backbone.get_classifier()
        nn.init.trunc_normal_(head.weight, std=0.02)
        nn.init.zeros_(head.bias)
        config = timm.data.resolve_model_data_config(self.backbone)
        self.register_buffer("mean", torch.tensor(config["mean"]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(config["std"]).view(1, 3, 1, 1) * 255)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone((images.float() - self.mean) / self.std).squeeze(1)

    def freeze_backbone(self, frozen: bool) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = not frozen
        for parameter in self.backbone.get_classifier().parameters():
            parameter.requires_grad = True


def load_model(folder: Path, device: torch.device) -> ImageClassifier:
    """Load a trained checkpoint folder, ready for prediction."""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    model = ImageClassifier(config["architecture"], pretrained=False)
    model.load_state_dict(load_file(folder / "model.safetensors"))
    return model.to(device).eval()
