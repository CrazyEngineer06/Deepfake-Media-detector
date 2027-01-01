"""Use the frame model and the temporal model together, and set the limits the app uses.

Usage: uv run python -m detectors.video.evaluate_combined configs/video_temporal_no_joins.yaml

The temporal model compares moments of a video, so it finds short alterations well but misses faces
that are altered all the time. The frame model is better at those. Each frame gets the stronger of
the two signs, both measured from the model's own 0.5% false alarm limit. All limits come from dev.

"No signs of altering" needs both models: the frame model must also be below its own lower limit.
Otherwise more face swaps would be called real than with the frame model alone.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file, save_file
from sklearn.linear_model import LogisticRegression

from common.config import REPO_ROOT, get_settings
from common.device import select_device
from detectors.image.model import load_model
from detectors.image.train import write_json
from detectors.video.check_temporal import score_orders
from detectors.video.evaluate_lavdf import (
    MISSED_FAKES,
    auc,
    clip_metrics,
    clip_table,
    interval,
)  # fmt: skip
from detectors.video.lavdf import Frames, score_frames
from detectors.video.temporal import TemporalHead, combine
from detectors.video.train_temporal import Clips, is_altered, score_clips
from evaluation.metrics import threshold_at_fpr

RATE, LENGTHS, VIDEOS = 12.5, (10, 20, 30), 1000


def real_videos(clips: Clips, seconds: int) -> list[np.ndarray]:
    """Random real clips joined with visible cuts."""
    rng, size = np.random.default_rng(0), round(seconds * RATE)
    real = [p for p in clips.parts if clips.frames.kind[p[0]] == "real"]
    return [
        np.concatenate([real[i] for i in rng.permutation(len(real))[:30]])[:size]
        for _ in range(VIDEOS)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = get_settings()
    device = select_device(settings.device)
    root, frame_folder = settings.data_dir / "lav-df", settings.model_dir / config["frame_model"]
    folder = settings.model_dir / config["name"]
    results = REPO_ROOT / "experiments" / config["name"]
    runs = json.loads((results / "dev.json").read_text(encoding="utf-8"))["runs"]
    name = max(  # the best random start on dev
        (n for n in runs if n.startswith("gru")), key=lambda n: max(runs[n]["dev_videos"].values())
    )
    head = TemporalHead("gru", config["width"]).to(device)
    head.load_state_dict(load_file(folder / f"{name}.safetensors"))

    data = {split: Clips(root, split, frame_folder, device) for split in ("dev", "test")}
    temporal = {split: score_clips(head, clips, device) for split, clips in data.items()}
    dev, parts = data["dev"], {}
    for key, logits in (("frame", dev.logits), ("temporal", temporal["dev"])):
        values, kinds, _ = clip_table(dev.frames, logits, 1, np.max)
        fake = is_altered(kinds)
        fit = LogisticRegression(alpha=1e-6, class_weight="balanced").fit(values[:, None], fake)
        parts[f"{key}_limit"] = float(threshold_at_fpr(values[~fake], 0.005))
        parts[f"{key}_scale"] = 1 / float(fit.coef_[0, 0])

    def table(split: str) -> tuple:
        logits = combine(data[split].logits, temporal[split], parts)
        return clip_table(data[split].frames, logits, 1, np.max)

    def long_scores(split: str, seconds: int) -> np.ndarray:
        videos = real_videos(data[split], seconds)
        scored = score_orders(head, data[split], videos, device)
        return np.array(
            [
                combine(data[split].logits[v], s, parts).max()
                for v, s in zip(videos, scored, strict=True)
            ]
        )

    _, frame_low = old_limits(frame_folder)
    values, kinds, _ = table("dev")
    fake = is_altered(kinds)
    high = float(threshold_at_fpr(values[~fake], 0.01))
    fit = LogisticRegression(alpha=1e-6, class_weight="balanced").fit(values[:, None], fake)
    temperature = 1 / float(fit.coef_[0, 0])
    bias = -float(fit.intercept_[0]) * temperature
    low = min(high, float(np.quantile(values[fake], MISSED_FAKES)), bias)
    by_length = {
        s: max(high, float(threshold_at_fpr(long_scores("dev", s), 0.01))) for s in LENGTHS
    }
    calibration = {
        "temperature": temperature,
        "bias": bias,
        "logit_threshold": high,
        "logit_threshold_by_seconds": by_length,
        "authentic_logit_threshold": low,
        "authentic_frame_limit": frame_low,
        "combine": "max",
        "step": 1,
        "parts": parts,
        "width": config["width"],
        "frame_model": config["frame_model"],
    }
    write_json(folder / "calibration.json", calibration)
    save_file(head.state_dict(), folder / "temporal.safetensors")

    report = {"temporal_model": name, "calibration": calibration}
    for split in ("dev", "test"):
        values, kinds, groups = table(split)
        # Every clip is judged as in the app: the limit depends on its length.
        seconds = np.array([data[split].frames.time[p[-1]] for p in data[split].parts])
        limits = np.select([seconds <= s for s in LENGTHS], list(by_length.values()), high)
        fake = is_altered(kinds)
        report[split] = clip_metrics(values - limits, kinds, 0.0, -np.inf)
        alone, _, _ = clip_table(data[split].frames, data[split].logits, 1, np.max)
        calm = (values < low) & (alone < frame_low)
        report[split]["called_real"] = {
            str(k): round(float(calm[kinds == k].mean()), 4) for k in np.unique(kinds)
        }
        report[split]["roc_auc"] = auc(values[fake], values[~fake])
        report[split]["roc_auc_ci95"] = interval(values, kinds, groups)
        report[split]["real_videos_with_cuts_flagged"] = {
            str(s): round(float((long_scores(split, s) > by_length[s]).mean()), 4) for s in LENGTHS
        }

    # Swapped photos shown as a still video of 5 seconds: a face that is altered all the time.
    model = load_model(frame_folder, device)
    report["swapped_photos_as_still_videos"] = {}
    for dataset, split in (("deepfakeface", "validation"), ("deepguard", "test")):
        frames = Frames(settings.data_dir / dataset, split)
        index = np.flatnonzero(frames.found)
        logits, features = score_frames(model, frames, index, device, features=True)
        x = torch.from_numpy(np.c_[features.astype(np.float32), logits])
        still = []
        with torch.inference_mode():
            for i in range(0, len(x), 128):
                batch = x[i : i + 128, None].expand(-1, 62, -1).to(device)
                mask = torch.ones(batch.shape[:2], dtype=torch.bool, device=device)
                still.append(head(batch, mask).max(1)[0].float().cpu().numpy())
        truth, both = frames.label[index] == 1, combine(logits, np.concatenate(still), parts)
        report["swapped_photos_as_still_videos"][dataset] = {
            key: {
                "roc_auc": auc(v[truth], v[~truth]),
                "swaps_flagged": round(float((v[truth] > limit).mean()), 4),
                "real_flagged": round(float((v[~truth] > limit).mean()), 4),
                "swaps_called_real": round(
                    float(((v < bottom) & (logits < frame_low))[truth].mean()), 4
                ),
            }
            for key, v, limit, bottom in (
                ("together", both, by_length[10], low),
                ("frame_model_alone", logits, *old_limits(frame_folder)),
            )
        }
    write_json(results / "combined.json", report)
    print(json.dumps(report, indent=1))


def old_limits(folder: Path) -> tuple[float, float]:
    saved = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    return saved["logit_threshold"], saved["authentic_logit_threshold"]


if __name__ == "__main__":
    main()
