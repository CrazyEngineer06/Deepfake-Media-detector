"""Fine-tune the text transformer.

Usage: uv run python -m detectors.text.train configs/text_generated_distilroberta.yaml

Each epoch uses every human training text once and a fresh, equally large draw of AI texts.
Rerunning the command resumes after the last finished epoch.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.nn.functional import binary_cross_entropy_with_logits

from common.config import REPO_ROOT, get_settings
from common.device import describe_device, select_device
from common.seeding import seed_everything
from detectors.image.train import write_json
from detectors.text.dataset import balanced_passages, labels, load_rows, random_passage
from detectors.text.model import WINDOW, load_model, make_batch, score_windows, tokenize
from evaluation.metrics import threshold_at_fpr


def batches(windows: list[list[int]], size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Random batches of similar length, which wastes little time on padding."""
    order, pool = rng.permutation(len(windows)), size * 50
    result = []
    for start in range(0, len(order), pool):
        part = sorted(order[start : start + pool], key=lambda i: len(windows[i]))
        result += [np.array(part[i : i + size]) for i in range(0, len(part), size)]
    return [result[i] for i in rng.permutation(len(result))]


def validate(model, tokenizer, windows, truth, names, device) -> dict:
    logits = score_windows(model, tokenizer, windows, device)
    flagged = logits > threshold_at_fpr(logits[truth == 0], 0.01)
    return {
        "roc_auc": round(float(roc_auc_score(truth, logits)), 4),
        "recall_at_1pct_fpr": round(float(flagged[truth == 1].mean()), 4),
        "by_generator": {
            str(n): round(float(flagged[names == n].mean()), 4) for n in np.unique(names)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, help="replaces the seed and extends the run name")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        config |= {"seed": args.seed, "name": f"{config['name']}_seed{args.seed}"}
    settings = get_settings()
    device = select_device(settings.device)
    root, output = settings.data_dir / "raid", settings.model_dir / config["name"]
    output.mkdir(parents=True, exist_ok=True)
    resume_path = output / "resume.pt"

    seed_everything(config["seed"])
    tokenizer, model = load_model(settings.model_dir / config["pretrained"], device)
    rows, held = load_rows(root, "train"), load_rows(root, "validation")
    truth, names = labels(held), np.array([r["generator"] for r in held])
    fixed = np.random.default_rng(1)  # the same validation passages after every epoch
    passages = [random_passage(r["text"], fixed) for r in held]
    held_windows = [t[:WINDOW] for t in tokenize(tokenizer, passages)]

    per_epoch = 2 * sum(r["label"] == 0 for r in rows)
    updates = math.ceil(per_epoch / config["batch_size"] / config["accumulation"])
    total = updates * config["epochs"]
    warmup = max(1, round(total * config["warmup_fraction"]))
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    optimiser = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config["weight_decay"]},
            {"params": plain, "weight_decay": 0.0},
        ],
        lr=config["lr"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda step: min((step + 1) / warmup, max(0.0, (total - step) / total))
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    run = {
        "config": config,
        "torch": torch.__version__,
        "device": describe_device(device),
        "texts_sha256": json.loads(
            (REPO_ROOT / "experiments/raid/manifest_summary.json").read_text(encoding="utf-8")
        )["texts_sha256"],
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
        scaler.load_state_dict(state["scaler"])

    for epoch in range(len(run["epochs"]), config["epochs"]):
        begun = time.perf_counter()
        seed_everything(config["seed"] * 1000 + epoch)
        rng = np.random.default_rng([config["seed"], epoch])
        texts, targets = balanced_passages(rows, rng)
        windows = [t[:WINDOW] for t in tokenize(tokenizer, texts)]
        plan = batches(windows, config["batch_size"], rng)
        model.train()
        losses = []
        for step, index in enumerate(plan, start=1):
            batch = make_batch(tokenizer, [windows[i] for i in index], device)
            with torch.autocast("cuda", torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits[:, 0]
            wanted = torch.tensor(targets[index], dtype=torch.float32, device=device)
            loss = binary_cross_entropy_with_logits(logits.float(), wanted)
            scaler.scale(loss / config["accumulation"]).backward()
            losses.append(loss.detach())
            if step % config["accumulation"] == 0 or step == len(plan):
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimiser)
                scaler.update()
                optimiser.zero_grad(set_to_none=True)
                scheduler.step()
            if step % 500 == 0:
                minutes = (time.perf_counter() - begun) / 60
                recent = float(torch.stack(losses[-500:]).mean())
                print(f"epoch {epoch} step {step}/{len(plan)} {recent:.3f} {minutes:.1f}m",
                      flush=True)  # fmt: skip
        entry = {
            "epoch": epoch,
            "texts": len(texts),
            "train_loss": round(float(torch.stack(losses).mean()), 4),
            "validation": validate(model, tokenizer, held_windows, truth, names, device),
            "minutes": round((time.perf_counter() - begun) / 60, 2),
        }
        best = max((e["validation"]["roc_auc"] for e in run["epochs"]), default=0)
        run["epochs"].append(entry)
        print(json.dumps(entry), flush=True)
        if entry["validation"]["roc_auc"] > best:
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)
        partial = resume_path.with_suffix(".tmp")
        torch.save(
            {
                "run": run,
                "model": model.state_dict(),
                "optimiser": optimiser.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
            },
            partial,
        )
        partial.replace(resume_path)
        write_json(REPO_ROOT / "experiments" / config["name"] / "training.json", run)
    print("training finished", flush=True)


if __name__ == "__main__":
    main()
