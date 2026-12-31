"""Turn each downloaded OpenFake file into face crops, then delete the raw file.

Usage: uv run python -m data.extract_openfake_faces
Runs next to scripts.download_openfake and stops when every planned file is done.

Kept: images with a clear face at least 64 pixels wide. Dropped: drawn or explicit content, judged
by generator family and caption. For validation and test files, the current image_synthetic model
also scores the full original image, so that both models can be compared on the same pictures.
"""

import ctypes
import hashlib
import io
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

from common.config import get_settings
from common.device import select_device
from data.hashing import jpeg_quality, perceptual_hash
from detectors.image.faces import MIN_FACE_SIDE, FaceFinder, face_region
from detectors.image.model import load_model
from detectors.image.preprocessing import five_crops, jpeg_bytes, to_rgb
from detectors.image.train import autocast
from scripts.download_openfake import TRAIN_FILES

PLANNED_FILES = TRAIN_FILES + 4
DRAWN = re.compile(r"pony|noobai|illustrious|anima|anime|ghibli|obsession|tiny-random", re.I)
UNWANTED = re.compile(
    r"\b(nude|naked|nsfw|topless|nipples?|breasts?|cleavage|lingerie|sex|sexy|erotic|bikini|"
    r"underwear|anime|manga|cartoon|1girl|1boy|illustration|3d render)\b",
    re.I,
)
SCHEMA = pa.schema(
    [
        ("path", pa.string()),
        ("label", pa.int8()),
        ("generator", pa.string()),
        ("type", pa.string()),
        ("sha256", pa.string()),
        ("phash", pa.uint64()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("format", pa.string()),
        ("jpeg_quality", pa.int16()),
        ("face_side", pa.float32()),
        ("region_side", pa.int16()),
        ("current_model_logit", pa.float32()),
    ]
)
finder: FaceFinder | None = None


def start_worker(model_dir: Path) -> None:
    global finder
    finder = FaceFinder(model_dir)


def process(content: bytes, row: dict, root: Path, score_old: bool) -> tuple:
    """Returns (reason, record, views); the record is None when the image is not kept."""
    if DRAWN.search(row["model"]) or UNWANTED.search(row.get("prompt") or ""):
        return "drawn_or_explicit", None, None
    try:
        with Image.open(io.BytesIO(content)) as file:
            kind, quality, image = file.format, jpeg_quality(file), to_rgb(file)
    except (OSError, ValueError, Image.DecompressionBombError):
        return "unreadable", None, None
    faces = finder.find(image)
    if not faces:
        return "no_clear_face", None, None
    face = faces[0]
    if max(face[2:]) < MIN_FACE_SIDE:
        return "small_face", None, None
    digest = hashlib.sha256(content).hexdigest()
    source = image
    if kind != "JPEG":  # give every image a JPEG history, so that its absence is not a giveaway
        rng = np.random.default_rng(int(digest[:16], 16))
        encoded = jpeg_bytes(image, int(rng.integers(75, 97)))
        source = Image.open(io.BytesIO(encoded)).convert("RGB")
    region = face_region(source, face)
    path = Path("faces") / digest[:2] / f"{digest}.jpg"
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_bytes(jpeg_bytes(region, 95, 0))
    record = {
        "path": path.as_posix(),
        "label": int(row["label"] == "fake"),
        "generator": row["model"],
        "type": row["type"],
        "sha256": digest,
        "phash": perceptual_hash(image),
        "width": image.width,
        "height": image.height,
        "format": kind,
        "jpeg_quality": quality,
        "face_side": max(face[2:]),
        "region_side": region.width,
        "current_model_logit": None,
    }
    return "kept", record, five_crops(image) if score_old else None


def extract(raw: Path, name: str, root: Path, pool: ProcessPoolExecutor, model, device) -> None:
    score_old = not name.startswith("core_train")
    records, counts = [], Counter()
    with pq.ParquetFile(raw) as file:
        columns = ["image", "label", "model", "type", "prompt"]
        for batch in file.iter_batches(batch_size=48, columns=columns):
            rows = batch.to_pylist()
            jobs = [pool.submit(process, r.pop("image")["bytes"], r, root, score_old) for r in rows]
            results = [job.result() for job in jobs]
            for reason, record, views in results:
                counts[reason] += 1
                if record is None:
                    continue
                if score_old:
                    crops = torch.from_numpy(views).permute(0, 3, 1, 2).to(device)
                    with torch.inference_mode(), autocast(device):
                        record["current_model_logit"] = model(crops).float().mean().item()
                records.append(record)
    target = root / "inventory" / f"{name}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(records, SCHEMA), partial)
    partial.replace(target)
    labels = Counter(r["label"] for r in records)
    print(f"{name}: {dict(counts)}, real {labels[0]}, generated {labels[1]}", flush=True)


def stay_awake() -> None:
    """Stop Windows from sleeping while this process runs. Nothing is changed permanently."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main() -> None:
    stay_awake()
    settings = get_settings()
    root, device = settings.data_dir / "openfake", select_device(settings.device)
    model = load_model(settings.model_dir / "image_synthetic_vit_small", device)
    with ProcessPoolExecutor(3, initializer=start_worker, initargs=(settings.model_dir,)) as pool:
        while len(list((root / "inventory").glob("*.parquet"))) < PLANNED_FILES:
            waiting = sorted((root / "ready").glob("*"), key=lambda p: p.stat().st_mtime)
            for marker in waiting:
                group, _, file = marker.name.partition("_")
                raw = root / "raw" / group / f"{file}.parquet"
                extract(raw, marker.name, root, pool, model, device)
                raw.unlink()  # its faces are saved, and the file can be downloaded again
                marker.unlink()
            if not waiting:
                time.sleep(20)
    print("all files processed", flush=True)


if __name__ == "__main__":
    main()
