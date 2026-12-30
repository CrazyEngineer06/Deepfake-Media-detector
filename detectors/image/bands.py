"""Set the verdict bands from validation scores and report how the test images fall into them.

Usage: uv run python -m detectors.image.bands image_synthetic_vit_small
Run after detectors.image.evaluate, whose saved scores it reads.

likely_manipulated: above the threshold that flags 1% of real validation images.
likely_authentic: below the score that only 0.5% of generated validation images fall under.
inconclusive: everything between.
"""

import argparse
import json

import numpy as np

from common.config import REPO_ROOT, get_settings
from detectors.image.dataset import load_rows
from detectors.image.train import write_json

MISSED_GENERATED = 0.005


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    settings = get_settings()
    root, folder = settings.data_dir / "tiny-genimage", settings.model_dir / args.name
    calibration = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    logits = np.load(folder / "logits.npz")

    generated = np.array([r["label"] for r in load_rows(root, "validation")]) == 1
    high = calibration["logit_threshold"]
    low = min(high, float(np.quantile(logits["validation"][generated], MISSED_GENERATED)))
    write_json(folder / "calibration.json", {**calibration, "authentic_logit_threshold": low})

    result = {"authentic_below": round(low, 4), "manipulated_above": round(high, 4)}
    for split in ("test_seen", "test_unseen"):
        names = np.array([r["generator"] for r in load_rows(root, split)])
        result[split] = {
            str(name): {
                "likely_authentic": round(float((x < low).mean()), 4),
                "inconclusive": round(float(((x >= low) & (x <= high)).mean()), 4),
                "likely_manipulated": round(float((x > high).mean()), 4),
            }
            for name in np.unique(names)
            for x in [logits[split][names == name]]
        }
    write_json(REPO_ROOT / "experiments" / args.name / "bands.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
