"""Train models that look at the order of frames, and test whether the order really helps.

Usage: uv run python -m detectors.video.train_temporal configs/video_temporal.yaml

1. The frozen frame model's features are saved once for clips it never saw in training ("head"),
   and for the dev and test clips.
2. Every kind of model is trained with every seed. "frame_only" gets the same data but sees one
   frame at a time: what it gains comes from the extra data, not from time.
3. Everything is chosen on dev. The test clips are scored once, in the right order, in a random
   order and backwards.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file, save_file
from torch.nn.functional import binary_cross_entropy_with_logits

from common.config import REPO_ROOT, get_settings
from common.device import describe_device, select_device
from common.seeding import seed_everything
from detectors.image.model import load_model
from detectors.image.train import write_json
from detectors.video.evaluate_lavdf import COMBINE, auc, clip_starts, clip_table, frame_report
from detectors.video.lavdf import Frames, score_frames
from detectors.video.temporal import TemporalHead
from evaluation.metrics import threshold_at_fpr

ORDERS = ("right", "shuffled", "backwards")


class Clips:
    """The saved features of one split, clip by clip."""

    def __init__(self, root: Path, split: str, folder: Path, device: torch.device) -> None:
        self.frames = Frames(root, split)
        self.parts = [p for p in clip_starts(self.frames) if len(p)]
        path = folder / f"features_{split}.npz"
        if not path.exists():
            found = np.flatnonzero(self.frames.found)
            logits, features = score_frames(
                load_model(folder, device), self.frames, found, device, features=True
            )
            partial = path.with_suffix(".tmp.npz")
            np.savez(partial, logits=logits, features=features, clips=self.frames.clip[found])
            partial.replace(path)
            print(split, len(found), "features saved", flush=True)
        saved = np.load(path)
        found = np.flatnonzero(self.frames.found)
        if not np.array_equal(saved["clips"], self.frames.clip[found]):
            raise SystemExit(f"{path} belongs to other clips. Delete it and run again.")
        self.untouched = (self.frames.label == 0) & ~self.frames.edge
        self.logits = np.full(len(self.frames), np.nan, np.float32)
        self.logits[found] = saved["logits"]
        self.row = np.full(len(self.frames), -1)
        self.row[found] = np.arange(len(found))
        self.x = np.concatenate(
            [saved["features"], saved["logits"][:, None].astype(np.float16)], axis=1
        )

    def batch(self, orders: list[np.ndarray], device: torch.device) -> tuple:
        """Padded inputs for frames given in the order in which the model should see them."""
        x = np.zeros((len(orders), max(map(len, orders)), self.x.shape[1]), np.float32)
        mask = np.zeros(x.shape[:2], bool)
        for i, order in enumerate(orders):
            x[i, : len(order)] = self.x[self.row[order]]
            mask[i, : len(order)] = True
        return torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device)


def move_piece(order: np.ndarray, movable: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cut a short unaltered piece out of a clip and put it back somewhere else in the same clip."""
    length = int(rng.integers(4, 17))
    if len(order) < 2 * length:
        return order
    start = int(rng.integers(len(order) - length + 1))
    if not movable[order[start : start + length]].all():
        return order
    rest = np.delete(order, np.s_[start : start + length])
    return np.insert(rest, int(rng.integers(len(rest) + 1)), order[start : start + length])


def hide_joins(part: np.ndarray, clips: Clips, rng: np.random.Generator) -> np.ndarray:
    """Make joins useless as a sign: unaltered frames get them too, and altered ones lose them.

    LAV-DF pastes altered pieces into real clips. Without this a model learns to find the cuts,
    flags ordinary edited videos and misses videos that were altered from beginning to end.
    """
    frames, choice = clips.frames, rng.random()
    if choice < 0.5:
        for _ in range(int(rng.integers(1, 4))):
            part = move_piece(part, clips.untouched, rng)
    elif choice < 0.65:
        other = clips.parts[rng.integers(len(clips.parts))]
        part = np.r_[part[: rng.integers(len(part)) + 1], other[rng.integers(len(other)) :]]
    elif choice < 0.85:
        inside = part[(frames.label[part] == 1) & ~frames.edge[part]]
        if len(inside) >= 4:
            part = inside
        else:  # equally short pieces of unaltered clips, so that length says nothing
            start = rng.integers(len(part))
            part = part[start : start + int(rng.integers(4, 17))]
    return part


@torch.inference_mode()
def score_clips(
    model: TemporalHead, clips: Clips, device: torch.device, order: str = "right", seed: int = 0
) -> np.ndarray:
    """One logit per frame, stored at the frame's true place whatever order the model saw."""
    model.eval()
    rng = np.random.default_rng(seed)
    result = np.full(len(clips.frames), np.nan)
    by_length = sorted(clips.parts, key=len)
    for i in range(0, len(by_length), 64):
        seen = by_length[i : i + 64]
        if order == "shuffled":
            seen = [rng.permutation(p) for p in seen]
        elif order == "backwards":
            seen = [p[::-1] for p in seen]
        logits = model(*clips.batch(seen, device)).float().cpu().numpy()
        for k, p in enumerate(seen):
            result[p] = logits[k, : len(p)]
    return result


def train_head(
    kind: str, seed: int, config: dict, train: Clips, dev: Clips, device: torch.device
) -> tuple[TemporalHead, list[dict]]:
    """The model of the epoch that was best on dev."""
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = TemporalHead(kind, config["width"]).to(device)
    values = torch.from_numpy(train.x.astype(np.float32))
    model.mean.copy_(values.mean(0))
    model.std.copy_(values.std(0).clamp_min(1e-4))
    del values
    usable = ~train.frames.edge
    label = train.frames.label
    weight = (usable & (label == 0)).sum() / (usable & (label == 1)).sum()
    size = config["batch_size"]
    steps = len(train.parts) // size
    optimiser = torch.optim.AdamW(
        model.parameters(), config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, config["lr"], total_steps=steps * config["epochs"], pct_start=0.1
    )
    history, best, kept = [], 0.0, None
    for epoch in range(config["epochs"]):
        model.train()
        losses = []
        shuffled = rng.permutation(len(train.parts))
        for step in range(steps):
            orders = []
            for i in shuffled[step * size : (step + 1) * size]:
                part = train.parts[i]
                if config.get("hide_joins"):
                    part = hide_joins(part, train, rng)
                length = min(len(part), config["frames"])
                start = rng.integers(len(part) - length + 1)
                orders.append(part[start : start + length])
            x, mask = train.batch(orders, device)
            target = torch.zeros(mask.shape, device=device)
            counted = torch.zeros(mask.shape, device=device)
            for i, order in enumerate(orders):
                target[i, : len(order)] = torch.from_numpy(label[order].astype(np.float32))
                counted[i, : len(order)] = torch.from_numpy(usable[order].astype(np.float32))
            loss = binary_cross_entropy_with_logits(
                model(x, mask), target, weight=counted * (1 + (weight - 1) * target),
                reduction="sum",
            ) / counted.sum()  # fmt: skip
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()
            losses.append(loss.item())
        logits = score_clips(model, dev, device)
        moments, videos = dev_scores(dev, logits)
        history.append(
            {
                "epoch": epoch,
                "loss": round(float(np.mean(losses)), 4),
                "moments": moments,
                "videos": videos,
            }
        )
        score = moments + max(videos.values())
        if score > best:
            best, kept = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(kept)
    return model, history


def is_altered(kinds: np.ndarray) -> np.ndarray:
    return np.isin(kinds, ["video", "video_and_audio"])


def dev_scores(clips: Clips, logits: np.ndarray) -> tuple[float, dict[str, float]]:
    """How well moments and whole videos are told apart."""
    videos = {}
    for name, combine in COMBINE.items():
        values, kinds, _ = clip_table(clips.frames, logits, 1, combine)
        fake = is_altered(kinds)
        videos[name] = auc(values[fake], values[~fake])
    return frame_report(clips.frames, logits)["altered_vs_audio_only_clips"], videos


def test_report(clips: Clips, logits: np.ndarray, combine: str, limit: float) -> dict:
    values, kinds, _ = clip_table(clips.frames, logits, 1, COMBINE[combine])
    fake = is_altered(kinds)
    return {
        "videos_roc_auc": auc(values[fake], values[~fake]),
        "altered_flagged": round(float((values[fake] > limit).mean()), 4),
        "real_flagged": round(float((values[kinds == "real"] > limit).mean()), 4),
        "audio_only_flagged": round(float((values[kinds == "audio"] > limit).mean()), 4),
        "moments": frame_report(clips.frames, logits),
    }


def gain_interval(clips: Clips, one: tuple, other: tuple, rounds: int = 1000) -> dict:
    """ROC-AUC of one scoring minus another on the same videos, with a 95% interval."""
    a, kinds, groups = clip_table(clips.frames, one[0], 1, COMBINE[one[1]])
    b, _, _ = clip_table(clips.frames, other[0], 1, COMBINE[other[1]])
    fake = is_altered(kinds)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng, gains = np.random.default_rng(0), []
    for _ in range(rounds):
        index = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        f = fake[index]
        gains.append(auc(a[index][f], a[index][~f]) - auc(b[index][f], b[index][~f]))
    return {
        "gain": round(auc(a[fake], a[~fake]) - auc(b[fake], b[~fake]), 4),
        "ci95": [round(float(v), 4) for v in np.percentile(gains, [2.5, 97.5])],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--dev-only", action="store_true", help="do not touch the test clips")
    parser.add_argument("--reuse", action="store_true", help="use the models of a --dev-only run")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = get_settings()
    device = select_device(settings.device)
    root = settings.data_dir / "lav-df"
    frame_folder = settings.model_dir / config["frame_model"]
    output = settings.model_dir / config["name"]
    output.mkdir(parents=True, exist_ok=True)
    if args.reuse:
        path = REPO_ROOT / "experiments" / config["name"] / "dev.json"
        earlier = json.loads(path.read_text(encoding="utf-8"))
        if earlier["config"] != config:
            raise SystemExit("The saved models belong to a different config.")
    splits = ("head", "dev") if args.dev_only else ("head", "dev", "test")
    data = {split: Clips(root, split, frame_folder, device) for split in splits}

    moments, videos = dev_scores(data["dev"], data["dev"].logits)
    runs = {"frame_model": {"dev_moments": moments, "dev_videos": videos}}
    scores = {"frame_model": data["dev"].logits}
    models = {}
    print("frame_model", moments, max(videos.values()), flush=True)
    for kind in config["kinds"]:
        for seed in config["seeds"]:
            begun = time.perf_counter()
            name = f"{kind}_{seed}"
            if args.reuse:
                models[name] = TemporalHead(kind, config["width"]).to(device)
                models[name].load_state_dict(load_file(output / f"{name}.safetensors"))
                history = earlier["runs"][name]["epochs"]
            else:
                models[name], history = train_head(
                    kind, seed, config, data["head"], data["dev"], device
                )
            scores[name] = score_clips(models[name], data["dev"], device)
            moments, videos = dev_scores(data["dev"], scores[name])
            runs[name] = {"dev_moments": moments, "dev_videos": videos, "epochs": history}
            save_file(models[name].state_dict(), output / f"{name}.safetensors")
            seconds = round(time.perf_counter() - begun)
            print(name, moments, max(videos.values()), f"{seconds} s", flush=True)

    # One way of combining frames and one limit per model, both from dev.
    for name, run in runs.items():
        run["combine"] = max(run["dev_videos"], key=run["dev_videos"].get)
        values, kinds, _ = clip_table(data["dev"].frames, scores[name], 1, COMBINE[run["combine"]])
        run["limit"] = float(threshold_at_fpr(values[~is_altered(kinds)], 0.01))

    def dev_mean(kind: str) -> float:
        return float(
            np.mean([max(runs[f"{kind}_{s}"]["dev_videos"].values()) for s in config["seeds"]])
        )

    report = {
        "config": config,
        "torch": torch.__version__,
        "device": describe_device(device),
        "dev_videos_mean_over_seeds": {k: round(dev_mean(k), 4) for k in config["kinds"]},
        "chosen_on_dev": max((k for k in config["kinds"] if k != "frame_only"), key=dev_mean),
        "runs": runs,
    }
    if not args.dev_only:
        test = data["test"]
        saved = {"frame_model": test.logits}
        for name, run in runs.items():
            if name == "frame_model":
                run["test"] = {
                    "right": test_report(test, test.logits, run["combine"], run["limit"])
                }
                continue
            run["test"] = {}
            for order in ORDERS:
                logits = score_clips(models[name], test, device, order)
                run["test"][order] = test_report(test, logits, run["combine"], run["limit"])
                saved[f"{name}_{order}"] = logits
        np.savez_compressed(output / "test_logits.npz", **saved)
        report["gains"] = {}
        for seed in config["seeds"]:
            name = f"{report['chosen_on_dev']}_{seed}"
            mine = (saved[f"{name}_right"], runs[name]["combine"])
            control = f"frame_only_{seed}"
            report["gains"][str(seed)] = {
                "over_frame_model": gain_interval(
                    test, mine, (test.logits, runs["frame_model"]["combine"])
                ),
                "over_frame_only_control": gain_interval(
                    test, mine, (saved[f"{control}_right"], runs[control]["combine"])
                ),
                "over_own_shuffled_frames": gain_interval(
                    test, mine, (saved[f"{name}_shuffled"], runs[name]["combine"])
                ),
            }
    name = "dev.json" if args.dev_only else "results.json"
    write_json(REPO_ROOT / "experiments" / config["name"] / name, report)
    shown = {k: v for k, v in report.items() if k not in ("runs", "config")}
    shown["test"] = {
        name: {o: {k: v for k, v in t.items() if k != "moments"} for o, t in run["test"].items()}
        for name, run in runs.items()
        if "test" in run
    }
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main()
