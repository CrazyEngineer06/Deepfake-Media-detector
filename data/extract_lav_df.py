"""Cut aligned faces from a sample of LAV-DF clips, reading them straight from the archive.

Usage: uv run python -m data.extract_lav_df --workers 4

A frame is labelled fake only if the picture was altered at that moment. LAV-DF's own splits are
kept: a real clip and all fakes made from it are always in the same one. VoxCeleb2 identities are
not in the metadata, so the same speaker may occur in two splits.
"""

import argparse
import json
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import get_settings
from data.build_raid_manifest import number
from detectors.video.alignment import LandmarkFinder, align
from detectors.video.frames import VideoError, sample_frames

RATE = 12.5  # every second frame
SIDE, ZOOM = 256, 0.9  # a little wider than the model's crop, so that training can move it
# "head" holds further training groups that the frame model never saw. The temporal model learns
# from these, because features of clips the frame model was trained on look too good.
GROUPS = {"train": 1800, "dev": 400, "test": 600, "head": 1500}
SHARDS = {"train": 12, "dev": 4, "test": 8, "head": 20}


def kind(row: dict) -> str:
    if row["modify_video"]:
        return "video_and_audio" if row["modify_audio"] else "video"
    return "audio" if row["modify_audio"] else "real"


def choose(metadata: list[dict], split: str) -> list[dict]:
    """The same groups on every run: a real clip and what was made from it.

    Training takes one altered video per group, testing takes every kind.
    """
    groups: dict[str, dict[str, list[dict]]] = {}
    for row in metadata:
        if row["split"] == ("train" if split == "head" else split):
            group = row["original"] or row["file"]
            groups.setdefault(group, {}).setdefault(kind(row), []).append(row)
    order = sorted(groups, key=lambda g: number("lav-df", g))
    chosen = []
    skip = GROUPS["train"] if split == "head" else 0
    usable = [g for g in order if "real" in groups[g] and "video" in groups[g]]
    for group in usable[skip : skip + GROUPS[split]]:
        pick = number("variant", group)
        wanted = ["real", "video", "video_and_audio", "audio"]
        if split == "head":  # only clips that were saved again, see train_lavdf.py
            wanted = ["video", "video_and_audio", "audio"]
        if split == "train":
            wanted = ["real", ("video", "video_and_audio", "audio")[pick % 3]]
            if wanted[1] == "audio":
                wanted.append("video")
        for name in wanted:
            options = groups[group].get(name, [])
            if options:
                row = options[pick % len(options)]
                chosen.append({**row, "group": group, "kind": name})
    return chosen


def index_archive(archive: Path) -> dict[str, tuple[int, int]]:
    """Where each clip lies in the archive. Saved once, because the archive is large."""
    path = archive.with_suffix(".index.json")
    if not path.exists():
        with tarfile.open(archive) as file:
            entries = {
                m.name.split("/", 1)[1]: (m.offset_data, m.size)
                for m in file
                if m.name.endswith(".mp4")
            }
        path.write_text(json.dumps(entries), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def is_fake(time: float, periods: list[list[float]], margin: float = 0.0) -> bool:
    return any(start - margin <= time <= end + margin for start, end in periods)


def extract(job: tuple[str, int, list[dict]]) -> dict:
    split, shard, clips = job
    settings = get_settings()
    root = settings.data_dir / "lav-df"
    finder = LandmarkFinder(settings.model_dir)
    name = f"{split}-{shard:02d}"
    rows, offset, unreadable = [], 0, 0
    with (
        (root / "LAV-DF.tar").open("rb") as archive,
        (root / "faces" / f"{name}.tmp").open("wb") as crops,
        tempfile.TemporaryDirectory() as folder,
    ):
        for clip in clips:
            archive.seek(clip["offset"])
            video = Path(folder) / "clip.mp4"
            video.write_bytes(archive.read(clip["size"]))
            try:
                for time, frame in sample_frames(video, RATE):
                    faces = finder.find(frame)
                    data = b""
                    if faces:
                        crop = align(frame, faces[0][1], ZOOM, size=SIDE)[:, :, ::-1]
                        data = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 97])[1]
                        data = data.tobytes()
                        crops.write(data)
                    altered = clip["modify_video"]
                    rows.append(
                        {
                            "clip": clip["file"],
                            "group": clip["group"],
                            "kind": clip["kind"],
                            "time": time,
                            "label": int(altered and is_fake(time, clip["fake_periods"])),
                            # The first and last moments of an edit are neither one nor the other.
                            "edge": bool(
                                altered
                                and is_fake(time, clip["fake_periods"], 0.08)
                                and not is_fake(time, clip["fake_periods"], -0.04)
                            ),
                            "offset": offset,
                            "length": len(data),  # 0 when no face was found
                        }
                    )
                    offset += len(data)
            except VideoError:
                unreadable += 1
    (root / "faces" / f"{name}.tmp").replace(root / "faces" / f"{name}.bin")
    pq.write_table(pa.Table.from_pylist(rows), root / "faces" / f"{name}.parquet")
    return {
        "shard": name,
        "clips": len(clips),
        "unreadable": unreadable,
        "frames": len(rows),
        "without_face": sum(r["length"] == 0 for r in rows),
        "fake_frames": sum(r["label"] for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = get_settings().data_dir / "lav-df"
    (root / "faces").mkdir(exist_ok=True)
    metadata = json.loads((root / "metadata.min.json").read_text(encoding="utf-8"))
    places = index_archive(root / "LAV-DF.tar")
    jobs = []
    for split in ("dev", "test", "train", "head"):
        clips = choose(metadata, split)
        for clip in clips:
            clip["offset"], clip["size"] = places[clip["file"]]
        groups = sorted({c["group"] for c in clips})
        shard_of = {g: i % SHARDS[split] for i, g in enumerate(groups)}
        for shard in range(SHARDS[split]):
            if not (root / "faces" / f"{split}-{shard:02d}.parquet").exists():
                jobs.append((split, shard, [c for c in clips if shard_of[c["group"]] == shard]))
        print(split, len(groups), "groups", len(clips), "clips", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(extract, jobs):
            print(json.dumps(result), flush=True)
    print("extraction finished", flush=True)


if __name__ == "__main__":
    main()
