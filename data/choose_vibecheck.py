"""Choose the VIBECHECK clips used for testing. Nothing from this dataset is used for training.

Usage: uv run python -m data.choose_vibecheck

Needs metadata.csv from https://huggingface.co/datasets/nask-deepfakes/VIBECHECK, which asks for
acceptance of its research license. The order depends only on the file names.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

from common.config import get_settings

COUNTS = {
    "fake/dreamidv": 40,
    "fake/bfs_video": 40,
    "fake/ff_inswapper": 40,
    "fake/ff_hyperswap": 40,
    "fake/ff_alphaface": 30,
    "fake/ff_simswap": 30,
    "fake/liveportrait": 40,
    "evaluation_only/xdub": 40,
    "evaluation_only/infinitetalk": 40,
}
PRIME = 2**31 - 1


def order(path: str) -> int:
    value = 7
    for character in path:
        value = (value * 48271 + ord(character) * 7919) % PRIME
    for _ in range(3):
        value = value * 48271 % PRIME
    return value


def choose(root: Path) -> list[dict]:
    with (root / "metadata.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    folders = defaultdict(list)
    for row in rows:
        folders[row["file"].rsplit("/", 1)[0]].append(row)
    chosen = []
    for folder, count in COUNTS.items():
        chosen += sorted(folders[folder], key=lambda r: order(r["file"]))[:count]
    return chosen


def main() -> None:
    root = get_settings().data_dir / "vibecheck"
    chosen = choose(root)
    for folder in COUNTS:
        rows = [r for r in chosen if r["file"].startswith(folder + "/")]
        people = len({r["claimed_id"] for r in rows})
        longest = max(float(r["duration_s"]) for r in rows)
        print(folder, len(rows), "clips,", people, "people, longest", longest, "s")
    (root / "chosen.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
