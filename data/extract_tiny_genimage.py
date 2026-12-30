"""Extract Tiny-GenImage to image files and record what each file looks like.

Usage: uv run python -m data.extract_tiny_genimage
Writes images/ and one inventory file per shard; finished shards are skipped on a rerun.
"""

import argparse
import hashlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from common.config import get_settings
from data.hashing import jpeg_quality, perceptual_hash

GENERATORS = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("label", pa.int8()),
        ("generator", pa.string()),
        ("original_name", pa.string()),
        ("sha256", pa.string()),
        ("phash", pa.uint64()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("mode", pa.string()),
        ("format", pa.string()),
        ("file_size", pa.int64()),
        ("jpeg_quality", pa.int16()),
    ]
)


def describe(row: dict) -> tuple[dict, bytes]:
    content = row["image"]["bytes"]
    generator = GENERATORS[row["generator"]]
    if row["label"] != int(generator != "Real"):
        raise ValueError(f"Label and generator disagree: {row['label']}, {generator}")
    sha256 = hashlib.sha256(content).hexdigest()
    with Image.open(io.BytesIO(content)) as image:
        record = {
            "path": f"images/{sha256[:2]}/{sha256}.{image.format.lower()}",
            "label": row["label"],
            "generator": generator,
            "original_name": row["image"]["path"],
            "sha256": sha256,
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
            "format": image.format,
            "file_size": len(content),
            "jpeg_quality": jpeg_quality(image),
            "phash": perceptual_hash(image),
        }
    return record, content


def extract_shard(shard: Path, root: Path) -> int:
    output = root / "inventory" / shard.name
    if output.exists():
        return pq.read_metadata(output).num_rows
    records = []
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=100):
        for row in batch.to_pylist():
            record, content = describe(row)
            target = root / record["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            records.append(record)
    output.parent.mkdir(exist_ok=True)
    partial = output.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(records, SCHEMA), partial)
    partial.replace(output)  # the inventory only appears once the shard is complete
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = get_settings().data_dir / "tiny-genimage"
    shards = sorted((root / "raw" / "data").glob("*.parquet"))
    with ProcessPoolExecutor(args.workers) as pool:
        counts = list(pool.map(extract_shard, shards, [root] * len(shards)))
    print(f"{sum(counts)} images from {len(shards)} shards")


if __name__ == "__main__":
    main()
