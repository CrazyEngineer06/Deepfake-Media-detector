"""Train an image classifier from a YAML config.

Usage: uv run python -m detectors.image.train configs/image_synthetic_vit_small.yaml
       add --check to test memorisation and speed without a full run
Rerunning the command resumes an interrupted run from its last finished epoch.
"""

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader

from common.config import REPO_ROOT, get_settings
from common.device import describe_device, select_device
from common.seeding import seed_everything
from detectors.image.dataset import ImageDataset, load_rows
from detectors.image.model import ImageClassifier


def autocast(device: torch.device) -> torch.autocast:
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def make_loader(dataset: ImageDataset, config: dict, training: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config["batch_size"] * (1 if training else 2),
        shuffle=training,
        drop_last=training,
        num_workers=config["workers"],
        persistent_workers=config["workers"] > 0,
        pin_memory=True,
    )


@torch.inference_mode()
def predict(model: ImageClassifier, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    logits = []
    for images, _ in loader:
        with autocast(device):
            logits.append(model(images.to(device, non_blocking=True)).float().cpu())
    return torch.cat(logits).numpy()


def validation_metrics(rows: list[dict], logits: np.ndarray) -> dict:
    labels = np.array([r["label"] for r in rows])
    generators = np.array([r["generator"] for r in rows])
    loss = binary_cross_entropy_with_logits(
        torch.from_numpy(logits), torch.from_numpy(labels).float()
    )
    return {
        "loss": round(loss.item(), 4),
        "roc_auc": round(float(roc_auc_score(labels, logits)), 5),
        "by_generator": {
            str(g): round(float(roc_auc_score(labels[m], logits[m])), 4)
            for g in np.unique(generators[labels == 1])
            for m in [(generators == g) | (labels == 0)]
        },
    }


def make_optimiser(
    model: ImageClassifier, lr: float, config: dict, total_updates: int, warmup: bool
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    trainable = [p for p in model.parameters() if p.requires_grad]
    groups = [  # biases and normalisation scales are not decayed
        {"params": [p for p in trainable if p.ndim > 1], "weight_decay": config["weight_decay"]},
        {"params": [p for p in trainable if p.ndim <= 1], "weight_decay": 0.0},
    ]
    optimiser = torch.optim.AdamW(groups, lr=lr)
    warmup_updates = max(1, round(total_updates * config["warmup_fraction"])) if warmup else 0

    def factor(update: int) -> float:
        if not warmup:
            return 1.0
        if update < warmup_updates:
            return (update + 1) / warmup_updates
        progress = (update - warmup_updates) / max(1, total_updates - warmup_updates)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return optimiser, torch.optim.lr_scheduler.LambdaLR(optimiser, factor)


def train_epoch(model, loader, optimiser, scheduler, device, accumulation: int) -> float:
    model.train()
    total, updates = 0.0, len(loader) // accumulation
    for step, (images, labels) in enumerate(loader):
        if step == updates * accumulation:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float()
        with autocast(device):
            loss = binary_cross_entropy_with_logits(model(images), labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Loss is not finite")
        (loss / accumulation).backward()
        total += loss.item()
        if (step + 1) % accumulation == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
            scheduler.step()
    return total / (updates * accumulation)


def check(config: dict, root: Path, device: torch.device) -> None:
    """Memorise 64 images, then time 100 training steps."""
    rows = load_rows(root, "train")
    half = [[r for r in rows if r["label"] == label][:32] for label in (0, 1)]
    fixed = ImageDataset(root, half[0] + half[1], training=False)
    images = torch.stack([fixed[i][0] for i in range(64)]).to(device)
    labels = torch.tensor([fixed[i][1] for i in range(64)], device=device)
    model = ImageClassifier(config["architecture"], pretrained=True).to(device).train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for _ in range(40):
        for part in torch.randperm(64, device=device).split(32):
            with autocast(device):
                loss = binary_cross_entropy_with_logits(model(images[part]), labels[part])
            loss.backward()
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode(), autocast(device):
        correct = ((model(images) > 0) == labels.bool()).float().mean().item()
    print(f"memorised {correct:.0%} of 64 images, final loss {loss.item():.4f}")

    batches = iter(make_loader(ImageDataset(root, rows, training=True), config, training=True))
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for step in range(120):
        if step == 20:  # skip worker start-up
            start = time.perf_counter()
        batch, target = next(batches)
        with autocast(device):
            loss = binary_cross_entropy_with_logits(
                model(batch.to(device)), target.to(device).float()
            )
        loss.backward()
        optimiser.step()
        optimiser.zero_grad(set_to_none=True)
        loss.item()
    seconds = (time.perf_counter() - start) / 100
    print(
        f"{seconds:.3f} s per step of {config['batch_size']}, about "
        f"{seconds * len(rows) / config['batch_size'] / 60:.1f} min per epoch, "
        f"peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB"
    )


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def train(config: dict, root: Path, device: torch.device) -> None:
    output = get_settings().model_dir / config["name"]
    output.mkdir(parents=True, exist_ok=True)
    resume_path = output / "resume.pt"
    train_rows, validation_rows = load_rows(root, "train"), load_rows(root, "validation")
    loader = make_loader(ImageDataset(root, train_rows, training=True), config, training=True)
    validation = make_loader(ImageDataset(root, validation_rows, training=False), config, False)
    updates = len(loader) // config["accumulation"]
    git = ["git", "-C", str(REPO_ROOT)]
    run = {
        "config": config,
        "git_commit": subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip(),
        "uncommitted_changes": bool(subprocess.check_output([*git, "status", "--porcelain"])),
        "manifest_sha256": hashlib.sha256((root / "manifest.parquet").read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "device": describe_device(device),
        "epochs": [],
    }

    model = ImageClassifier(config["architecture"], pretrained=True).to(device)
    state = torch.load(resume_path, weights_only=True) if resume_path.exists() else None
    if state:
        if state["run"]["config"] != config:
            raise SystemExit(f"{resume_path} belongs to a different config. Rename the run.")
        run = state["run"]
        model.load_state_dict(state["model"])

    optimiser = scheduler = None
    for epoch in range(len(run["epochs"]), config["max_epochs"]):
        scores = [e["validation"]["roc_auc"] for e in run["epochs"]]
        if scores and len(scores) - 1 - int(np.argmax(scores)) >= config["patience"]:
            print("No recent improvement; stopping early")
            break
        seed_everything(config["seed"] + epoch)
        head_only = epoch < config["head_epochs"]
        if optimiser is None or epoch == config["head_epochs"]:
            model.freeze_backbone(head_only)
            lr = config["head_lr"] if head_only else config["backbone_lr"]
            total = updates * (config["max_epochs"] - config["head_epochs"])
            optimiser, scheduler = make_optimiser(model, lr, config, total, warmup=not head_only)
            if state and state["head_only"] == head_only:
                optimiser.load_state_dict(state["optimiser"])
                scheduler.load_state_dict(state["scheduler"])
        start = time.perf_counter()
        loss = train_epoch(model, loader, optimiser, scheduler, device, config["accumulation"])
        metrics = validation_metrics(validation_rows, predict(model, validation, device))
        minutes = round((time.perf_counter() - start) / 60, 2)
        run["epochs"].append(
            {
                "epoch": epoch,
                "train_loss": round(loss, 4),
                "minutes": minutes,
                "validation": metrics,
            }
        )
        print(json.dumps(run["epochs"][-1]), flush=True)
        if metrics["roc_auc"] > max(scores, default=0):
            save_file(model.state_dict(), output / "model.safetensors")
            write_json(output / "config.json", {**config, "best_epoch": epoch})
        partial = resume_path.with_suffix(".tmp")
        torch.save(
            {
                "run": run,
                "head_only": head_only,
                "model": model.state_dict(),
                "optimiser": optimiser.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            partial,
        )
        partial.replace(resume_path)
        write_json(REPO_ROOT / "experiments" / config["name"] / "training.json", run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = get_settings()
    device = select_device(settings.device)
    seed_everything(config["seed"])
    root = settings.data_dir / "tiny-genimage"
    (check if args.check else train)(config, root, device)


if __name__ == "__main__":
    main()
