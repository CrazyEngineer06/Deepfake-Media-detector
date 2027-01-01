"""Train the face-swap model on self-blended faces.

Usage: uv run python -m detectors.video.train_blend configs/image_face_swap_vit_small.yaml

Every batch holds real faces and one new fake made from each. Real faces come from OpenFake's
training files. Rerunning the command resumes after the last finished epoch.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from common.config import REPO_ROOT, get_settings
from common.device import describe_device, select_device
from common.seeding import seed_everything
from detectors.image.model import ImageClassifier
from detectors.image.train import make_optimiser, predict, train_epoch, write_json
from detectors.image.train_faces import in_calibration, load_files, training_rows
from detectors.video.alignment import LandmarkFinder
from detectors.video.blending import SHAPES, clean_pair, compress, training_pair
from evaluation.metrics import threshold_at_fpr


def read_rgb(path: Path) -> np.ndarray:
    return cv2.imread(str(path))[:, :, ::-1].copy()


def with_landmarks(rows: list[dict], root: Path, model_dir: Path, name: str) -> list[dict]:
    """Real rows in which the main face is found again, with its five points. Saved once."""
    cache = root / "landmarks" / f"{name}.json"
    if not cache.exists():
        finder, points = LandmarkFinder(model_dir), {}
        for row in rows:
            faces = finder.find(read_rgb(root / row["path"]))
            if faces:
                points[row["sha256"]] = np.round(faces[0][1], 2).tolist()
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(points), encoding="utf-8")
    points = json.loads(cache.read_text(encoding="utf-8"))
    return [{**r, "points": points[r["sha256"]]} for r in rows if r["sha256"] in points]


class PairDataset(Dataset):
    """Item 2i is a real face and item 2i + 1 its blended copy, both uint8 3 x 224 x 224."""

    def __init__(self, root: Path, rows: list[dict], quality: int | None = None) -> None:
        self.root, self.rows, self.quality = root, rows, quality

    def __len__(self) -> int:
        return 2 * len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, float]:
        row = self.rows[index // 2]
        rgb = read_rgb(self.root / row["path"])
        crop = clean_pair(rgb, np.array(row["points"]), int(row["sha256"][:8], 16))[index % 2]
        if self.quality:
            crop = compress(crop, self.quality)
        return torch.from_numpy(crop.copy()).permute(2, 0, 1), float(index % 2)


class TrainingPairs(Dataset):
    def __init__(self, root: Path, rows: list[dict]) -> None:
        self.root, self.rows = root, rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> np.ndarray:
        row = self.rows[index]
        seed = int(torch.randint(2**62, (1,)))
        pair = training_pair(read_rgb(self.root / row["path"]), np.array(row["points"]), seed)
        return np.stack(pair)


def collate(pairs: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    images = torch.from_numpy(np.concatenate(pairs)).permute(0, 3, 1, 2)
    return images, torch.tensor([0.0, 1.0]).repeat(len(pairs))


def evaluation_loader(root: Path, rows: list[dict], quality: int | None = None) -> DataLoader:
    return DataLoader(PairDataset(root, rows, quality), batch_size=64, num_workers=3)


def pair_metrics(logits: np.ndarray) -> dict:
    truth = np.arange(len(logits)) % 2
    threshold = threshold_at_fpr(logits[truth == 0], 0.01)
    return {
        "roc_auc": round(float(roc_auc_score(truth, logits)), 4),
        "recall_at_1pct_fpr": round(float((logits[truth == 1] > threshold).mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = get_settings()
    device = select_device(settings.device)
    root, output = settings.data_dir / "openfake", settings.model_dir / config["name"]
    output.mkdir(parents=True, exist_ok=True)
    resume_path = output / "resume.pt"

    held = [r for rows in load_files(root, "core_validation").values() for r in rows]
    blocked = {r["sha256"] for r in held} | {r["phash"] for r in held}
    real = [r for r in training_rows(load_files(root, "core_train")) if r["label"] == 0]
    real = [r for r in real if r["sha256"] not in blocked and r["phash"] not in blocked]
    rows = with_landmarks(real, root, settings.model_dir, "train")
    held = with_landmarks(
        [r for r in held if r["label"] == 0], root, settings.model_dir, "validation"
    )
    held = [r for r in held if not in_calibration(r)]
    print(f"{len(rows)} training faces, {len(held)} validation faces", flush=True)

    seed_everything(config["seed"])
    model = ImageClassifier(config["architecture"], pretrained=True).to(device)
    loader = DataLoader(
        TrainingPairs(root, rows), batch_size=config["batch_size"], shuffle=True, drop_last=True,
        num_workers=config["workers"], collate_fn=collate, persistent_workers=True,
        pin_memory=True,
    )  # fmt: skip
    total = len(loader) // config["accumulation"] * config["epochs"]
    optimiser, scheduler = make_optimiser(model, config["lr"], config, total, warmup=True)
    run = {
        "config": config,
        "torch": torch.__version__,
        "device": describe_device(device),
        "training_faces": len(rows),
        "validation_faces": len(held),
        "blend_shapes": SHAPES,
        "epochs": [],
    }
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
        torch.manual_seed(config["seed"] * 1000 + epoch)
        loss = train_epoch(model, loader, optimiser, scheduler, device, config["accumulation"])
        entry = {
            "epoch": epoch,
            "train_loss": round(loss, 4),
            "clean": pair_metrics(predict(model, evaluation_loader(root, held), device)),
            "jpeg_50": pair_metrics(predict(model, evaluation_loader(root, held, 50), device)),
            "minutes": round((time.perf_counter() - begun) / 60, 2),
        }
        # Videos are compressed, so both conditions count equally.
        score = entry["clean"]["roc_auc"] + entry["jpeg_50"]["roc_auc"]
        best = max(
            (e["clean"]["roc_auc"] + e["jpeg_50"]["roc_auc"] for e in run["epochs"]), default=0
        )
        run["epochs"].append(entry)
        print(json.dumps(entry), flush=True)
        if score > best:
            save_file(model.state_dict(), output / "model.safetensors")
            write_json(output / "config.json", {**config, "best_epoch": epoch})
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
