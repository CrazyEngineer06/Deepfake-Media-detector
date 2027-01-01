"""Cut faces from real photos and face-swapped ones.

Usage: uv run python -m data.extract_face_swaps deepfakeface   (training and validation)
       uv run python -m data.extract_face_swaps deepguard      (test only)

DeepGuard has true pairs: a photo and the same photo with a swapped face. They are cut at the same
place and otherwise left as published.

In DeepFakeFace, a swapped picture shows the person of the real photo with the same name, but pasted
into another photo, and it is always a 512 x 512 JPEG. The real photo is therefore cut to a square,
resized and saved with the JPEG quality of its partner. Otherwise size and file history would give
the class away.
"""

import argparse
import csv
import io
import json
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from common.config import get_settings
from data.build_raid_manifest import number
from data.extract_lav_df import SIDE, ZOOM
from data.hashing import jpeg_quality
from detectors.video.alignment import LandmarkFinder, align
from detectors.video.blending import compress

TRAIN_PAIRS, VALIDATION_PAIRS = 12_000, 1_000
MIN_FACE = 60  # pixels
MIN_CHANGE = 2.0  # mean difference in the face; below this the tool did not swap anything
WORKERS = 4


def deepfakeface_pairs(root: Path) -> list[tuple[str, str, str, str]]:
    """(split, group, real name, fake name). The number at the start of a name is the person."""
    names = []
    for archive in ("wiki.zip", "insight.zip"):
        with zipfile.ZipFile(root / "raw" / archive) as file:
            names.append(
                {"/".join(n.split("/")[-2:]): n for n in file.namelist() if n.endswith(".jpg")}
            )
    real, fake = names
    wanted = {"validation": VALIDATION_PAIRS, "train": TRAIN_PAIRS}
    pairs, counts = [], Counter()
    for name in sorted(real.keys() & fake.keys(), key=lambda n: number("dff", n)):
        person = name.split("/")[-1].split("_")[0]
        split = "validation" if number("person", person) % 10 == 0 else "train"
        if counts[split] < wanted[split]:
            counts[split] += 1
            pairs.append((split, person, real[name], fake[name]))
    return pairs


def deepguard_pairs(root: Path) -> list[tuple[str, str, str, str]]:
    with (root / "metadata.csv").open(encoding="utf-8", newline="") as file:
        return [
            ("test", r["target_face"], r["real_file"], r["fake_file"]) for r in csv.DictReader(file)
        ]


def decode(data: bytes) -> np.ndarray | None:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if image is None else image[:, :, ::-1].copy()


def like_partner(real: np.ndarray, box: np.ndarray, partner: bytes) -> np.ndarray:
    """The largest square around the face, at the size and JPEG quality of the swapped picture."""
    with Image.open(io.BytesIO(partner)) as file:
        side_out, quality = file.width, jpeg_quality(file) or 90
    height, width = real.shape[:2]
    side = min(height, width)
    left = int(np.clip(box[0] + box[2] / 2 - side / 2, 0, width - side))
    top = int(np.clip(box[1] + box[3] / 2 - side / 2, 0, height - side))
    square = real[top : top + side, left : left + side]
    method = cv2.INTER_AREA if side > side_out else cv2.INTER_CUBIC
    return compress(cv2.resize(square, (side_out, side_out), interpolation=method), quality)


def extract(job: tuple[str, int, list]) -> dict:
    dataset, shard, pairs = job
    settings = get_settings()
    root = settings.data_dir / dataset
    finder = LandmarkFinder(settings.model_dir)
    split = pairs[0][0]
    path = root / "faces" / f"{split}-{shard:02d}.bin"
    archives = [None, None]
    if dataset == "deepfakeface":
        archives = [zipfile.ZipFile(root / "raw" / n) for n in ("wiki.zip", "insight.zip")]
    rows, dropped, offset = [], Counter(), 0
    with path.open("wb") as crops:
        for _, group, *names in pairs:
            data = [a.read(n) if a else (root / n).read_bytes()
                    for a, n in zip(archives, names, strict=True)]  # fmt: skip
            real, fake = (decode(d) for d in data)
            if real is None or fake is None:
                dropped["unreadable"] += 1
                continue
            faces = finder.find(real)
            if faces and dataset == "deepfakeface":
                real = like_partner(real, faces[0][0], data[1])
                faces = finder.find(real)
            # A true pair is cut at one place. Otherwise each picture has its own face.
            others = finder.find(fake) if dataset == "deepfakeface" else faces
            if not faces or not others:
                dropped["no clear face"] += 1
                continue
            if min(max(faces[0][0][2:]), max(others[0][0][2:])) < MIN_FACE:
                dropped["face too small"] += 1
                continue
            pair = [
                align(image, found[0][1], ZOOM, size=SIDE)
                for image, found in ((real, faces), (fake, others))
            ]
            if dataset == "deepguard":
                middle = np.s_[90:200, 80:176]
                if np.abs(pair[0][middle].astype(int) - pair[1][middle]).mean() < MIN_CHANGE:
                    dropped["nothing was swapped"] += 1
                    continue
            for label, crop in enumerate(pair):
                jpeg = cv2.imencode(
                    ".jpg", crop[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97]
                )[1].tobytes()  # fmt: skip
                crops.write(jpeg)
                rows.append(
                    {
                        "clip": names[label],
                        "group": group,
                        "kind": ("real", "swap")[label],
                        "time": 0.0,
                        "label": label,
                        "edge": False,
                        "offset": offset,
                        "length": len(jpeg),
                    }
                )
                offset += len(jpeg)
    pq.write_table(pa.Table.from_pylist(rows), path.with_suffix(".parquet"))
    return {"split": split, "shard": shard, "pairs": len(rows) // 2, "dropped": dict(dropped)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["deepfakeface", "deepguard"])
    args = parser.parse_args()
    root = get_settings().data_dir / args.dataset
    (root / "faces").mkdir(exist_ok=True)
    pairs = {"deepfakeface": deepfakeface_pairs, "deepguard": deepguard_pairs}[args.dataset](root)
    jobs = []
    for split in sorted({p[0] for p in pairs}):
        part = [p for p in pairs if p[0] == split]
        count = max(1, len(part) // 1500)
        jobs += [(args.dataset, i, part[i::count]) for i in range(count)]
    total: Counter = Counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        for result in pool.map(extract, jobs):
            total[f"{result['split']} pairs"] += result["pairs"]
            for reason, amount in result["dropped"].items():
                total[f"{result['split']} dropped: {reason}"] += amount
    print(json.dumps(total, indent=1))


if __name__ == "__main__":
    main()
