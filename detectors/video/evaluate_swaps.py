"""Test a face model on face swaps from a dataset that was never used for training or tuning.

Usage: uv run python -m detectors.video.evaluate_swaps video_face_vit_small

The limit between "real" and "swapped" is set on DeepFakeFace validation pairs and then used
unchanged on DeepGuard, whose real photos come from FFHQ. Both used InsightFace for the swap, so
this tests new people and photos, not an unknown swapping tool.
"""

import argparse
import json

import numpy as np

from common.config import REPO_ROOT, get_settings
from common.device import select_device
from detectors.image.model import load_model
from detectors.image.train import write_json
from detectors.video.evaluate_lavdf import auc
from detectors.video.lavdf import Frames, score_frames
from evaluation.metrics import threshold_at_fpr


def best_split(logits: np.ndarray, truth: np.ndarray) -> float:
    """The limit with the highest accuracy when both classes are equally common."""
    options = np.quantile(logits, np.linspace(0.01, 0.99, 197))
    accuracy = [((logits > t) == truth).mean() for t in options]
    return float(options[int(np.argmax(accuracy))])


def report(logits: np.ndarray, truth: np.ndarray, limit: float, strict: float) -> dict:
    real, fake = logits[truth == 0], logits[truth == 1]
    rng = np.random.default_rng(0)
    pairs = np.arange(len(real))  # a photo and its swap are drawn together
    accuracies, aucs = [], []
    for _ in range(300):
        i = rng.choice(pairs, len(pairs))
        accuracies.append(((real[i] <= limit).mean() + (fake[i] > limit).mean()) / 2)
        aucs.append(auc(fake[i], real[i]))

    def interval(x):
        return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]

    return {
        "pairs": len(real),
        "accuracy": round(float(((real <= limit).mean() + (fake > limit).mean()) / 2), 4),
        "accuracy_ci95": interval(accuracies),
        "swaps_caught": round(float((fake > limit).mean()), 4),
        "real_wrongly_flagged": round(float((real > limit).mean()), 4),
        "roc_auc": auc(fake, real),
        "roc_auc_ci95": interval(aucs),
        "strict_limit": {
            "swaps_caught": round(float((fake > strict).mean()), 4),
            "real_wrongly_flagged": round(float((real > strict).mean()), 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    settings = get_settings()
    device = select_device(settings.device)
    model = load_model(settings.model_dir / args.name, device)
    result = {}
    for dataset, split in (("deepfakeface", "validation"), ("deepguard", "test")):
        frames = Frames(settings.data_dir / dataset, split)
        logits, _ = score_frames(model, frames, np.arange(len(frames)), device)
        if dataset == "deepfakeface":
            limit = best_split(logits, frames.label)
            strict = threshold_at_fpr(logits[frames.label == 0], 0.01)
        result[dataset] = report(logits, frames.label, limit, strict)
    write_json(REPO_ROOT / "experiments" / args.name / "face_swaps.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
