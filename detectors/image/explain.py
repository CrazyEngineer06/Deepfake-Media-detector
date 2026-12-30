"""Grad-CAM for the ViT classifier: which patches influenced the score."""

import torch

from detectors.image.model import ImageClassifier


def grad_cam(model: ImageClassifier, images: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    """Return one 14 x 14 map per image, from 0 to 1.

    sign is +1 to show evidence for "generated" and -1 to show evidence for "real".
    """
    kept = {}

    def keep(_module, _inputs, output: torch.Tensor) -> None:
        kept["tokens"] = output
        output.retain_grad()

    handle = model.backbone.blocks[-1].norm1.register_forward_hook(keep)
    try:
        with torch.enable_grad():
            logits = model(images)
            model.zero_grad(set_to_none=True)
            (logits * sign).sum().backward()
    finally:
        handle.remove()
    tokens, gradients = kept["tokens"], kept["tokens"].grad
    model.zero_grad(set_to_none=True)
    patches = slice(model.backbone.num_prefix_tokens, None)
    weights = gradients[:, patches].mean(dim=1, keepdim=True)
    cam = (tokens[:, patches].detach() * weights).sum(dim=2).clamp(min=0)
    cam = cam / cam.amax(dim=1, keepdim=True).clamp(min=1e-8)
    side = int(cam.shape[1] ** 0.5)
    return cam.view(-1, side, side).float()
