"""Score damaged copies of the seen-generator test images, and check the heatmaps.

Usage: uv run python -m detectors.image.robustness image_synthetic_vit_small
The threshold stays the one chosen on validation images. Nothing is tuned on these results.
"""

import argparse
import io
import json

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from common.config import REPO_ROOT, get_settings
from common.device import select_device
from detectors.image.dataset import ImageDataset, load_rows
from detectors.image.evaluate import FiveCropDataset
from detectors.image.explain import grad_cam
from detectors.image.inference import reasons_not_to_judge
from detectors.image.model import ImageClassifier, load_model
from detectors.image.preprocessing import CROP_SIZE, CROPS, five_crops, jpeg_bytes, to_rgb
from detectors.image.train import autocast, write_json


def resized(image: Image.Image, scale: float) -> Image.Image:
    return image.resize([max(1, round(s * scale)) for s in image.size], Image.Resampling.LANCZOS)


def damage(image: Image.Image, kind: str, amount: float) -> Image.Image:
    if kind == "jpeg":
        return Image.open(io.BytesIO(jpeg_bytes(image, int(amount)))).convert("RGB")
    if kind == "resize":
        return resized(image, amount)
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(amount))
    if kind == "crop":  # keep the centre
        width, height = (round(s * amount) for s in image.size)
        left, top = (image.width - width) // 2, (image.height - height) // 2
        return image.crop((left, top, left + width, top + height))
    return image


CONDITIONS = [("none", 0)]
CONDITIONS += [("jpeg", q) for q in (90, 70, 50, 30)]
CONDITIONS += [("resize", 0.75), ("resize", 0.5), ("crop", 0.75), ("blur", 1.0), ("blur", 2.0)]


class DamagedDataset(FiveCropDataset):
    def __init__(self, root, rows, kind: str, amount: float) -> None:
        super().__init__(root, rows)
        self.kind, self.amount = kind, amount

    def load(self, index: int) -> Image.Image:
        with Image.open(self.root / self.rows[index]["path"]) as file:
            return damage(to_rgb(file), self.kind, self.amount)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, bool]:
        image = self.load(index)
        crops = five_crops(image)
        judged = not reasons_not_to_judge(image.size, crops)
        return torch.from_numpy(crops).permute(0, 3, 1, 2), judged


@torch.inference_mode()
def score_damaged(model, dataset, device) -> tuple[np.ndarray, np.ndarray]:
    """Logits, and whether the API would give a verdict at all."""
    logits, judged = [], []
    for crops, ok in DataLoader(dataset, batch_size=32, num_workers=3):
        with autocast(device):
            output = model(crops.flatten(0, 1).to(device))
        logits.append(output.float().view(-1, len(CROPS)).mean(1).cpu())
        judged.append(ok)
    return torch.cat(logits).numpy(), torch.cat(judged).numpy()


def measures(logits: np.ndarray, judged: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    flagged = (logits > threshold) & judged
    return {
        "images": len(labels),
        "roc_auc": round(float(roc_auc_score(labels, logits)), 4),
        "recall": round(float((logits[labels == 1] > threshold).mean()), 4),
        "false_positive_rate": round(float((logits[labels == 0] > threshold).mean()), 4),
        "with_quality_rules": {
            "recall": round(float(flagged[labels == 1].mean()), 4),
            "false_positive_rate": round(float(flagged[labels == 0].mean()), 4),
            "real_not_judged": round(float((~judged[labels == 0]).mean()), 4),
            "generated_not_judged": round(float((~judged[labels == 1]).mean()), 4),
        },
    }


def deletion_test(model: ImageClassifier, dataset: ImageDataset, device: torch.device) -> dict:
    """Hide the hottest fifth of patches, then a random fifth. The hottest should matter more."""
    generator = torch.Generator().manual_seed(0)
    drops = {"hottest": [], "random": []}
    for images, _ in DataLoader(dataset, batch_size=32):
        images = images.to(device)
        with torch.inference_mode():
            before = model(images)
        sign = torch.where(before > 0, 1.0, -1.0)
        cam = grad_cam(model, images, sign).flatten(1)
        hidden_count = cam.shape[1] // 5
        side, patch = int(cam.shape[1] ** 0.5), CROP_SIZE // int(cam.shape[1] ** 0.5)
        average = images.float().mean(dim=(2, 3), keepdim=True)
        noise = torch.rand(cam.shape, generator=generator).to(device)
        for name, ranking in (("hottest", cam + noise * 1e-6), ("random", noise)):
            mask = torch.zeros_like(cam)
            mask.scatter_(1, ranking.topk(hidden_count).indices, 1.0)
            mask = mask.view(-1, 1, side, side)
            mask = mask.repeat_interleave(patch, 2).repeat_interleave(patch, 3)
            with torch.inference_mode():
                after = model(images.float() * (1 - mask) + average * mask)
            drops[name].append(((before - after) * sign).cpu())
    hottest, random = (torch.cat(drops[k]).numpy() for k in ("hottest", "random"))
    return {
        "images": len(hottest),
        "mean_support_lost_hottest": round(float(hottest.mean()), 3),
        "mean_support_lost_random": round(float(random.mean()), 3),
        "share_where_hottest_matters_more": round(float((hottest > random).mean()), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    settings = get_settings()
    device = select_device(settings.device)
    root = settings.data_dir / "tiny-genimage"
    folder = settings.model_dir / args.name
    model = load_model(folder, device)
    threshold = json.loads((folder / "calibration.json").read_text())["logit_threshold"]
    output = REPO_ROOT / "experiments" / args.name

    rows = [r for r in load_rows(root, "validation")]
    sample = np.random.default_rng(0).permutation(len(rows))[:640]
    result = deletion_test(model, ImageDataset(root, [rows[i] for i in sample], False), device)
    write_json(output / "heatmap_deletion_test.json", result)
    print(result, flush=True)

    torch.cuda.empty_cache()

    rows = load_rows(root, "test_seen")
    labels = np.array([r["label"] for r in rows])
    result = {}
    for kind, amount in CONDITIONS:
        logits, judged = score_damaged(model, DamagedDataset(root, rows, kind, amount), device)
        name = f"{kind}_{amount}" if kind != "none" else "undamaged"
        result[name] = measures(logits, judged, labels, threshold)
        print(name, result[name], flush=True)
        write_json(output / "robustness.json", result)


if __name__ == "__main__":
    main()
