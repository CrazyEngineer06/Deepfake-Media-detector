"""Teach the self-blending model real lip-sync fakes from LAV-DF.

Usage: uv run python -m detectors.video.train_lavdf configs/image_face_vit_small.yaml

Half of the real frames come from untouched moments of altered clips. The only way to tell those
from altered moments is the face, not how the file was encoded. With "only_resaved_clips" the other
half comes from audio-only fakes. Original clips were never saved again by the authors, so using
them as real examples would teach the model to recognise a second encoding.

With "swap_pairs", real face swaps from DeepFakeFace are added, with as many real photos.

Self-blended pairs stay in the mix so that the model does not forget them. Rerunning resumes after
the last finished epoch.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import save_file
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from common.config import REPO_ROOT, get_settings
from common.device import describe_device, select_device
from common.seeding import seed_everything
from detectors.image.model import load_model
from detectors.image.train import make_optimiser, predict, train_epoch, write_json
from detectors.image.train_faces import in_calibration, load_files, training_rows
from detectors.video.blending import training_pair
from detectors.video.evaluate_lavdf import frame_report
from detectors.video.lavdf import CropDataset, Frames, score_frames
from detectors.video.train_blend import evaluation_loader, pair_metrics, read_rgb, with_landmarks


class BlendedFaces(Dataset):
    """A real face or its blended copy, chosen by the index, so that both occur equally."""

    def __init__(self, root: Path, rows: list[dict]) -> None:
        self.root, self.rows = root, rows

    def __len__(self) -> int:
        return 2 * len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, float]:
        row = self.rows[i // 2]
        seed = int(torch.randint(2**62, (1,)))
        pair = training_pair(read_rgb(self.root / row["path"]), np.array(row["points"]), seed)
        return torch.from_numpy(pair[i % 2].copy()).permute(2, 0, 1), float(i % 2)


def epoch_frames(frames: Frames, rng: np.random.Generator, only_resaved: bool) -> np.ndarray:
    """All altered frames and as many real ones: half from altered clips, half from others."""
    usable = frames.found & ~frames.edge
    altered = np.isin(frames.kind, ["video", "video_and_audio"])
    fake = np.flatnonzero(usable & (frames.label == 1))
    same = np.flatnonzero(usable & altered & (frames.label == 0))
    others = frames.kind == "audio" if only_resaved else ~altered
    other = np.flatnonzero(usable & others)
    half = len(fake) // 2
    return np.r_[fake, rng.choice(same, half, False), rng.choice(other, len(fake) - half, False)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = get_settings()
    device = select_device(settings.device)
    faces_root, root = settings.data_dir / "openfake", settings.data_dir / "lav-df"
    start = settings.model_dir / config["start_from"]
    output = settings.model_dir / config["name"]
    output.mkdir(parents=True, exist_ok=True)
    resume_path = output / "resume.pt"

    held = [r for rows in load_files(faces_root, "core_validation").values() for r in rows]
    blocked = {r["sha256"] for r in held} | {r["phash"] for r in held}
    real = [r for r in training_rows(load_files(faces_root, "core_train")) if r["label"] == 0]
    real = [r for r in real if r["sha256"] not in blocked and r["phash"] not in blocked]
    faces = with_landmarks(real, faces_root, settings.model_dir, "train")
    held = [r for r in held if r["label"] == 0 and not in_calibration(r)]
    held = with_landmarks(held, faces_root, settings.model_dir, "validation")

    frames, dev = Frames(root, "train"), Frames(root, "dev")
    usable = np.flatnonzero(dev.found & ~dev.edge)
    fake = usable[dev.label[usable] == 1]
    rest = np.random.default_rng(0).permutation(usable[dev.label[usable] == 0])[:9000]
    checked = np.sort(np.r_[fake, rest])

    swap_pairs = config.get("swap_pairs", 0)
    if swap_pairs:
        swaps = Frames(settings.data_dir / "deepfakeface", "train")
        swaps_held = Frames(settings.data_dir / "deepfakeface", "validation")

    seed_everything(config["seed"])
    model = load_model(start, device)
    size = 2 * int((frames.found & ~frames.edge & (frames.label == 1)).sum())
    per_epoch = (size + 2 * config["blended_faces"] + 2 * swap_pairs) // config["batch_size"]
    total = per_epoch // config["accumulation"] * config["epochs"]
    optimiser, scheduler = make_optimiser(model, config["lr"], config, total, warmup=True)
    run = {
        "config": config,
        "torch": torch.__version__,
        "device": describe_device(device),
        "lavdf_frames_per_epoch": size,
        "epochs": [],
    }
    print(size, "LAV-DF frames per epoch,", per_epoch, "steps", flush=True)
    if resume_path.exists():
        state = torch.load(resume_path, weights_only=True)
        if state["run"]["config"] != config:
            raise SystemExit(f"{resume_path} belongs to a different config. Rename the run.")
        run = state["run"]
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        scheduler.load_state_dict(state["scheduler"])

    for epoch in range(len(run["epochs"]), config["epochs"]):
        begun = time.perf_counter()
        rng = np.random.default_rng([config["seed"], epoch])
        torch.manual_seed(config["seed"] * 1000 + epoch)
        picked = [faces[i] for i in rng.permutation(len(faces))[: config["blended_faces"]]]
        chosen = epoch_frames(frames, rng, config["only_resaved_clips"])
        parts = [CropDataset(frames, chosen, training=True), BlendedFaces(faces_root, picked)]
        if swap_pairs:  # rows 2i and 2i + 1 are a real and a swapped face
            first = 2 * rng.permutation(len(swaps) // 2)[:swap_pairs]
            parts.append(CropDataset(swaps, np.r_[first, first + 1], training=True))
        mixed = ConcatDataset(parts)
        loader = DataLoader(
            mixed, batch_size=config["batch_size"], shuffle=True, drop_last=True,
            num_workers=config["workers"], pin_memory=True,
        )  # fmt: skip
        loss = train_epoch(model, loader, optimiser, scheduler, device, config["accumulation"])
        del loader
        logits = np.full(len(dev), np.nan)
        logits[checked], _ = score_frames(model, dev, checked, device)
        shown = Frames.__new__(Frames)  # the report needs only the checked frames
        for name in ("found", "edge", "label", "kind"):
            setattr(shown, name, getattr(dev, name)[checked])
        entry = {
            "epoch": epoch,
            "train_loss": round(loss, 4),
            "dev_moments": frame_report(shown, logits[checked]),
            "blended": pair_metrics(predict(model, evaluation_loader(faces_root, held), device)),
            "minutes": round((time.perf_counter() - begun) / 60, 2),
        }

        if swap_pairs:
            logits_held, _ = score_frames(model, swaps_held, np.arange(len(swaps_held)), device)
            entry["swaps"] = pair_metrics(logits_held)

        def score(e: dict) -> float:
            moments = e["dev_moments"]
            return (
                moments["altered_vs_audio_only_clips"]
                + moments["altered_vs_other_moments_of_the_same_clips"]
                + (e["swaps"]["roc_auc"] if "swaps" in e else 0)
            )

        best = max(map(score, run["epochs"]), default=0)
        run["epochs"].append(entry)
        print(json.dumps(entry), flush=True)
        if score(entry) > best:
            save_file(model.state_dict(), output / "model.safetensors")
            shutil.copy(start / "config.json", output / "config.json")
        partial = resume_path.with_suffix(".tmp")
        torch.save(
            {
                "run": run,
                "model": model.state_dict(),
                "optimiser": optimiser.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            partial,
        )
        partial.replace(resume_path)
        write_json(REPO_ROOT / "experiments" / config["name"] / "training.json", run)
    print("training finished", flush=True)


if __name__ == "__main__":
    main()
