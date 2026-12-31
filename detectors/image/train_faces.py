"""Train the generated-face model while its data is still downloading.

Usage: uv run python -m detectors.image.train_faces configs/image_face_generated_vit_small.yaml

Each time a new training file has been turned into face crops, the model trains on all files so
far, not only the newest, so that it does not drift towards it. When every file has arrived, a
final phase trains on everything. Rerunning the command resumes after the last finished epoch.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from PIL import Image
from safetensors.torch import save_file
from torch.utils.data import Dataset

from common.config import REPO_ROOT, get_settings
from common.device import describe_device, select_device
from common.seeding import seed_everything
from detectors.image.faces import augment_face, face_views
from detectors.image.model import ImageClassifier
from detectors.image.train import (
    make_loader,
    make_optimiser,
    predict,
    train_epoch,
    validation_metrics,
    write_json,
)
from evaluation.metrics import threshold_at_fpr
from scripts.download_openfake import TRAIN_FILES


class FaceDataset(Dataset):
    """Yields uint8 face views (3 x 224 x 224) and labels, where 1 means generated."""

    def __init__(self, root: Path, rows: list[dict], training: bool) -> None:
        self.root, self.rows, self.training = root, rows, training

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, float]:
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as file:
            region = file.convert("RGB")
        if self.training:
            rng = np.random.default_rng(int(torch.randint(2**62, (1,))))
            pixels = augment_face(region, rng)
        else:
            pixels = face_views(region)[0]
        return torch.from_numpy(pixels.copy()).permute(2, 0, 1), float(row["label"])


def load_files(root: Path, prefix: str) -> dict[str, list[dict]]:
    files = sorted((root / "inventory").glob(f"{prefix}*.parquet"))
    return {f.stem: pq.read_table(f).to_pylist() for f in files}


def in_calibration(row: dict) -> bool:
    """A fixed third of the validation file is kept for calibration and never used in training."""
    return int(row["sha256"][:8], 16) % 3 == 0


def training_rows(files: dict[str, list[dict]]) -> list[dict]:
    unique = {r["sha256"]: r for rows in files.values() for r in rows}
    return sorted(unique.values(), key=lambda r: r["sha256"])


def metrics_for(rows: list[dict], logits: np.ndarray) -> dict:
    labels = np.array([r["label"] for r in rows])
    names = np.array([r["generator"] for r in rows])
    threshold = threshold_at_fpr(logits[labels == 0], 0.01)
    flagged = logits > threshold
    return {
        **{k: v for k, v in validation_metrics(rows, logits).items() if k != "by_generator"},
        "recall_at_1pct_fpr": round(float(flagged[labels == 1].mean()), 4),
        "false_positives_by_source": {
            str(n): round(float(flagged[names == n].mean()), 4)
            for n in np.unique(names[labels == 0])
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = get_settings()
    device = select_device(settings.device)
    root = settings.data_dir / "openfake"
    output = settings.model_dir / config["name"]
    output.mkdir(parents=True, exist_ok=True)
    resume_path = output / "resume.pt"

    seed_everything(config["seed"])
    model = ImageClassifier(config["architecture"], pretrained=True).to(device)
    run = {
        "config": config,
        "torch": torch.__version__,
        "device": describe_device(device),
        "epochs": [],
    }
    state = torch.load(resume_path, weights_only=True) if resume_path.exists() else None
    if state:
        if state["run"]["config"] != config:
            raise SystemExit(f"{resume_path} belongs to a different config. Rename the run.")
        run = state["run"]
        model.load_state_dict(state["model"])

    while not (validation := load_files(root, "core_validation")):
        time.sleep(20)
    held_out = [r for rows in validation.values() for r in rows]
    # Pictures that also occur in the validation file must not be trained on.
    blocked = {r["sha256"] for r in held_out} | {r["phash"] for r in held_out}
    validation_rows = [r for r in held_out if not in_calibration(r)]
    validation_loader = make_loader(FaceDataset(root, validation_rows, False), config, False)

    def next_phase() -> tuple[str, dict[str, list[dict]]] | None:
        """What to train next: a pass over the files so far, or a final pass."""
        while True:
            done = run["epochs"]
            files = load_files(root, "core_train")
            if not done and files:
                return "head", files
            passes = sum(e["phase"] == "arriving" and e["files"] == len(files) for e in done)
            if files and len(files) < TRAIN_FILES and passes < config["epochs_per_file"]:
                return "arriving", files
            if len(files) == TRAIN_FILES:
                final = sum(e["phase"] == "final" for e in done)
                return ("final", files) if final < config["final_epochs"] else None
            time.sleep(20)

    optimiser = scheduler = previous = None
    while (step := next_phase()) is not None:
        phase, files = step
        rows = [
            r
            for r in training_rows(files)
            if r["sha256"] not in blocked and r["phash"] not in blocked
        ]
        number = len(run["epochs"])
        seed_everything(config["seed"] + number)
        loader = make_loader(FaceDataset(root, rows, training=True), config, training=True)
        if phase != previous:
            model.freeze_backbone(phase == "head")
            lr = config["head_lr"] if phase == "head" else config["backbone_lr"]
            total = len(loader) // config["accumulation"] * config["final_epochs"]
            optimiser, scheduler = make_optimiser(model, lr, config, total, warmup=phase == "final")
            if state and state["phase"] == phase:
                optimiser.load_state_dict(state["optimiser"])
                scheduler.load_state_dict(state["scheduler"])
            state, previous = None, phase

        start = time.perf_counter()
        loss = train_epoch(model, loader, optimiser, scheduler, device, config["accumulation"])
        del loader  # frees its worker processes
        entry = {
            "epoch": number,
            "phase": phase,
            "files": len(files),
            "images": len(rows),
            "generated_share": round(float(np.mean([r["label"] for r in rows])), 3),
            "train_loss": round(loss, 4),
            "minutes": 0.0,
            "validation": metrics_for(validation_rows, predict(model, validation_loader, device)),
        }
        entry["minutes"] = round((time.perf_counter() - start) / 60, 2)
        best = max((e["validation"]["roc_auc"] for e in run["epochs"]), default=0)
        run["epochs"].append(entry)
        print(json.dumps(entry), flush=True)
        if entry["validation"]["roc_auc"] > best:
            save_file(model.state_dict(), output / "model.safetensors")
            write_json(output / "config.json", {**config, "best_epoch": number})
        digest = hashlib.sha256("".join(r["sha256"] for r in rows).encode()).hexdigest()
        run["training_images_sha256"] = digest
        partial = resume_path.with_suffix(".tmp")
        torch.save(
            {
                "run": run,
                "phase": phase,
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
