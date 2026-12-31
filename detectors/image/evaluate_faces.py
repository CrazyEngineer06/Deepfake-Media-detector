"""Calibrate the generated-face model and compare it with the older whole-image model.

Usage: uv run python -m detectors.image.evaluate_faces image_face_generated_vit_small

Fixed before any test image was scored: five views averaged as logits, temperature fitted on the
calibration third of the validation file, and verdict thresholds set on the other two thirds (1% of
real faces flagged, 5% of generated faces called authentic). Test files only measure.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common.config import REPO_ROOT, get_settings
from common.device import select_device
from detectors.image.faces import VIEWS, face_views
from detectors.image.model import load_model
from detectors.image.train import autocast, write_json
from detectors.image.train_faces import in_calibration, load_files, training_rows
from evaluation.metrics import all_metrics, fit_temperature, threshold_at_fpr, with_confidence

TARGET_FPR = 0.01
MISSED_GENERATED = 0.05
OLD_MODEL = "image_synthetic_vit_small"
REPORTED = ["roc_auc", "recall_at_1pct_fpr", "recall", "false_positive_rate", "ece"]


class FaceViewDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict]) -> None:
        self.root, self.rows = root, rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.root / self.rows[index]["path"]) as file:
            return torch.from_numpy(face_views(file.convert("RGB"))).permute(0, 3, 1, 2)


@torch.inference_mode()
def score(model, root: Path, rows: list[dict], device: torch.device, dataset=None) -> np.ndarray:
    dataset = dataset or FaceViewDataset(root, rows)
    logits = []
    for views in DataLoader(dataset, batch_size=32, num_workers=3):
        with autocast(device):
            output = model(views.flatten(0, 1).to(device))
        logits.append(output.float().view(-1, len(VIEWS)).mean(1).cpu())
    return torch.cat(logits).numpy()


def bands(logits: np.ndarray, low: float, high: float) -> dict[str, float]:
    return {
        "likely_authentic": round(float((logits < low).mean()), 4),
        "inconclusive": round(float(((logits >= low) & (logits <= high)).mean()), 4),
        "likely_manipulated": round(float((logits > high).mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    device = select_device(settings.device)
    root, folder = settings.data_dir / "openfake", settings.model_dir / args.name
    model = load_model(folder, device)
    old = json.loads((settings.model_dir / OLD_MODEL / "calibration.json").read_text("utf-8"))

    held_out = [r for rows in load_files(root, "core_validation").values() for r in rows]
    sets = {
        "calibration": [r for r in held_out if in_calibration(r)],
        "validation": [r for r in held_out if not in_calibration(r)],
    }
    if not args.validation_only:
        used = training_rows(load_files(root, "core_train")) + held_out
        known = {r["sha256"] for r in used} | {r["phash"] for r in used}
        for name, prefix in {"test_unseen": "core_test", "test_reddit": "reddit_test"}.items():
            rows = training_rows(load_files(root, prefix))
            sets[name] = [r for r in rows if r["sha256"] not in known and r["phash"] not in known]
            print(name, len(rows), "faces, also in training:", len(rows) - len(sets[name]))

    labels = {k: np.array([r["label"] for r in rows]) for k, rows in sets.items()}
    names = {k: np.array([r["generator"] for r in rows]) for k, rows in sets.items()}
    new_logits = {k: score(model, root, rows, device) for k, rows in sets.items()}
    old_logits = {k: np.array([r["current_model_logit"] for r in rows]) for k, rows in sets.items()}
    temperature = fit_temperature(new_logits["calibration"], labels["calibration"])
    x, y = new_logits["validation"], labels["validation"]
    high = threshold_at_fpr(x[y == 0], TARGET_FPR)
    low = min(high, float(np.quantile(x[y == 1], MISSED_GENERATED)))
    write_json(
        folder / "calibration.json",
        {
            "temperature": temperature,
            "logit_threshold": high,
            "authentic_logit_threshold": low,
        },
    )

    models = {
        "new": (new_logits, temperature, low, high),
        "old": (
            old_logits,
            old["temperature"],
            old["authentic_logit_threshold"],
            old["logit_threshold"],
        ),
    }
    result = {"temperature": round(temperature, 4), "low": round(low, 4), "high": round(high, 4)}
    for split in [s for s in sets if s != "calibration"]:
        y, generator = labels[split], names[split]
        entry = {"real": int((y == 0).sum()), "generated": int((y == 1).sum())}
        for model_name, (logits, t, lower, upper) in models.items():
            x = logits[split]
            measured = with_confidence(
                lambda a, b, t=t, upper=upper: all_metrics(a, b, t, upper), x, y, rounds=200
            )
            entry[model_name] = {
                **{k: measured[k] for k in REPORTED},
                "bands_real": bands(x[y == 0], lower, upper),
                "bands_generated": bands(x[y == 1], lower, upper),
                "bands_by_source": {
                    str(g): {"images": int((generator == g).sum())}
                    | bands(x[generator == g], lower, upper)
                    for g in np.unique(generator)
                },
            }
        result[split] = entry
    if not args.validation_only:
        write_json(REPO_ROOT / "experiments" / args.name / "evaluation.json", result)
    for split in [s for s in sets if s != "calibration"]:
        print(f"\n{split}: {result[split]['real']} real, {result[split]['generated']} generated")
        for name in models:
            e = result[split][name]
            print(" ", name, {k: (e[k]["value"], e[k]["ci95"]) for k in REPORTED})
            print("     real", e["bands_real"], "\n     generated", e["bands_generated"])


if __name__ == "__main__":
    main()
