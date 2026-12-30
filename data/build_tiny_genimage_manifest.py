"""Deduplicate Tiny-GenImage, split it by generator and match its compression history.

Usage: uv run python -m data.build_tiny_genimage_manifest

The real images were already JPEGs, while the generated ones are PNGs. Each generated image
therefore gets one JPEG pass, with settings drawn from a real training image, so that both classes
have the same history before the shared preprocessing. Those copies are written to matched/.
"""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, JpegImagePlugin

from common.config import REPO_ROOT, get_settings
from data.extract_tiny_genimage import SCHEMA
from data.hashing import near_duplicate_groups
from detectors.image.preprocessing import CROP_SIZE, jpeg_bytes, to_rgb

UNSEEN_GENERATORS = {"BigGAN", "Midjourney"}
SEEN_SPLITS = {"train": 0.7, "validation": 0.1, "calibration": 0.1, "test_seen": 0.1}
MAX_HASH_DISTANCE = 2  # checked by eye: larger distances match unrelated images
SEED = 0
MANIFEST_SCHEMA = pa.schema(
    [
        *SCHEMA,
        ("subsampling", pa.int8()),
        ("original_path", pa.string()),
        ("source", pa.string()),
        ("licence", pa.string()),
        ("group_id", pa.string()),
        ("split", pa.string()),
    ]
)


def split_names(count: int, shares: dict[str, float]) -> list[str]:
    """Split names in fixed proportions; rounding leftovers go to the last split."""
    names = []
    for name, share in shares.items():
        names += [name] * round(count * share)
    return (names + [list(shares)[-1]] * count)[:count]


def assign_splits(records: list[dict], seed: int = SEED) -> None:
    """Hold out whole generators, and give each evaluation its own real images."""
    rng = np.random.default_rng(seed)
    generated = Counter(r["generator"] for r in records if r["label"])
    unseen = sum(n for g, n in generated.items() if g in UNSEEN_GENERATORS)
    unseen_share = unseen / sum(generated.values())
    real_shares = {k: v * (1 - unseen_share) for k, v in SEEN_SPLITS.items()}
    real_shares["test_unseen"] = unseen_share

    for generator in sorted({r["generator"] for r in records}):
        group = sorted((r for r in records if r["generator"] == generator), key=lambda r: r["path"])
        rng.shuffle(group)
        if generator in UNSEEN_GENERATORS:
            names = ["test_unseen"] * len(group)
        else:
            names = split_names(len(group), SEEN_SPLITS if group[0]["label"] else real_shares)
        for record, name in zip(group, names, strict=True):
            record["split"] = name


def remove_duplicates(records: list[dict]) -> list[dict]:
    records = sorted(records, key=lambda r: r["path"])
    hashes = np.array([r["phash"] for r in records], dtype=np.uint64)
    kept = {}
    for record, group in zip(
        records, near_duplicate_groups(hashes, MAX_HASH_DISTANCE), strict=True
    ):
        record["group_id"] = f"tiny-genimage-{record['sha256'][:16]}"
        kept.setdefault(int(group), record)
    return list(kept.values())


def chroma_subsampling(path: Path) -> int:
    with Image.open(path) as image:
        return JpegImagePlugin.get_sampling(image)


def write_matched(source: Path, target: Path, quality: int, subsampling: int) -> None:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as image:
            partial = target.with_suffix(".tmp")
            partial.write_bytes(jpeg_bytes(to_rgb(image), quality, subsampling))
        partial.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = get_settings().data_dir / "tiny-genimage"
    records = pq.read_table(root / "inventory").to_pylist()
    counts = {"downloaded": len(records)}

    records = remove_duplicates(records)
    counts["after_deduplication"] = len(records)
    # Only real images are greyscale or need enlarging among the seen data, so both would be
    # giveaways. BigGAN is always enlarged, which is why its results are reported separately.
    records = [
        r
        for r in records
        if r["label"] or (r["mode"] == "RGB" and min(r["width"], r["height"]) >= CROP_SIZE)
    ]
    counts["after_removing_unsuitable_real_images"] = len(records)
    assign_splits(records)

    with ProcessPoolExecutor(args.workers) as pool:
        real = [r for r in records if not r["label"]]
        sampling = pool.map(chroma_subsampling, [root / r["path"] for r in real], chunksize=100)
        for record, value in zip(real, sampling, strict=True):
            record["subsampling"] = value
        settings = [
            (r["jpeg_quality"], r["subsampling"])
            for r in real
            if r["split"] == "train" and r["subsampling"] in (0, 1, 2)
        ]
        rng = np.random.default_rng(SEED)
        jobs = []
        for record in records:
            record["original_path"] = record["path"]
            record["source"], record["licence"] = "Tiny-GenImage", "CC BY-NC-SA 4.0"
            if record["label"]:
                quality, subsampling = settings[rng.integers(len(settings))]
                record["jpeg_quality"], record["subsampling"] = quality, subsampling
                record["path"] = f"matched/{record['sha256'][:2]}/{record['sha256']}.jpg"
                paths = root / record["original_path"], root / record["path"]
                jobs.append((*paths, quality, subsampling))
        list(pool.map(write_matched, *zip(*jobs, strict=True), chunksize=50))

    records.sort(key=lambda r: r["original_path"])
    manifest = root / "manifest.parquet"
    pq.write_table(pa.Table.from_pylist(records, MANIFEST_SCHEMA), manifest)
    by_split = Counter((r["split"], r["generator"]) for r in records)
    summary = {
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "seed": SEED,
        "counts": counts,
        "splits": {
            split: {g: n for (s, g), n in sorted(by_split.items()) if s == split}
            for split in [*SEEN_SPLITS, "test_unseen"]
        },
    }
    output = REPO_ROOT / "experiments" / "tiny_genimage" / "manifest_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
