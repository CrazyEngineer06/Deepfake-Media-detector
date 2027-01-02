"""Run the app's own video detector on VIBECHECK, a dataset with only fakes.

Usage: uv run python -m detectors.video.evaluate_vibecheck [--part 0 --parts 3]

With --parts, several runs can share the work. A last run without it writes the report.

It measures how many fakes of each tool are found. Without real videos from the same cameras it
can't measure accuracy or false alarms. Nothing is tuned on these clips.
"""

import argparse
import json
from collections import defaultdict

import numpy as np

from common.config import REPO_ROOT, get_settings
from common.device import select_device
from data.choose_vibecheck import choose
from detectors.image.train import write_json
from detectors.video.frames import VideoError
from detectors.video.inference import AlteredFaceVideoDetector

BANDS = ("likely_manipulated", "inconclusive", "likely_authentic")


def wilson(hits: int, total: int) -> list[float]:
    """95% interval of a share."""
    share, z = hits / total, 1.96
    middle = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(share * (1 - share) / total + z * z / (4 * total**2)) / (1 + z * z / total)
    return [round(float(max(0, middle - half)), 3), round(float(min(1, middle + half)), 3)]


def summary(rows: list[dict]) -> dict:
    bands = [r["band"] for r in rows]
    return {
        "clips": len(rows),
        **{band: round(bands.count(band) / len(rows), 3) for band in BANDS},
        "flagged_ci95": wilson(bands.count(BANDS[0]), len(rows)),
        "median_probability": round(
            float(np.median([r["probability"] for r in rows if r["probability"] is not None])), 3
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    settings = get_settings()
    root = settings.data_dir / "vibecheck"
    device = select_device(settings.device)
    detector = AlteredFaceVideoDetector(settings.model_dir / settings.video_model, device)
    cache = root / f"results-{detector.version}-{args.part}of{args.parts}.json"
    results = {}
    for file in root.glob(f"results-{detector.version}-*.json"):
        results |= json.loads(file.read_text(encoding="utf-8"))
    for number, row in enumerate(choose(root), 1):
        name = row["file"]
        if name in results or number % args.parts != args.part or not (root / name).exists():
            continue
        try:
            found = detector.detect(root / name)
        except VideoError as error:
            print(name, error)
            continue
        results[name] = {"band": found.band, "probability": found.probability,
                         "family": row["family"], "method": name.split("/")[1]}  # fmt: skip
        if len(results) % 10 == 0:
            cache.write_text(json.dumps(results), encoding="utf-8")
            print(number, name, found.band, flush=True)
    cache.write_text(json.dumps(results), encoding="utf-8")
    if args.parts > 1:
        return
    groups = defaultdict(list)
    for row in results.values():
        groups[row["method"]].append(row)
        groups["all " + row["family"]].append(row)
    report = {"model": detector.version, "results": {k: summary(v) for k, v in groups.items()}}
    write_json(REPO_ROOT / "experiments" / settings.video_model / "vibecheck.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
