"""Score LAV-DF with a frame model and report results per moment and per video.

Usage: uv run python -m detectors.video.evaluate_lavdf image_face_swap_vit_small

How many frames per second to use and how to combine them is chosen on the dev split.
"""

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common.config import REPO_ROOT, get_settings
from common.device import select_device
from data.extract_lav_df import RATE
from detectors.image.model import load_model
from detectors.image.train import write_json
from detectors.video.lavdf import Frames, score_frames
from evaluation.metrics import threshold_at_fpr

LENGTHS = (10, 20, 30, 60)  # seconds
MISSED_FAKES = 0.05  # share of altered dev videos allowed below the "real" limit
STEPS = {"12.5": 1, "6.25": 2, "4.2": 3}  # frames per second: use every n-th stored frame


def smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Moving average that shrinks at the ends."""
    kernel = np.ones(min(width, len(x)))
    return np.convolve(x, kernel, "same") / np.convolve(np.ones(len(x)), kernel, "same")


COMBINE = {
    "mean": np.mean,
    "max": np.max,
    "top_3": lambda x: np.sort(x)[-3:].mean(),
    "top_10_percent": lambda x: np.sort(x)[-max(1, round(len(x) / 10)) :].mean(),
    "smooth_max_3": lambda x: smooth(x, 3).max(),
    "smooth_max_5": lambda x: smooth(x, 5).max(),
}


def auc(fake: np.ndarray, real: np.ndarray) -> float:
    truth = np.r_[np.ones(len(fake)), np.zeros(len(real))]
    return round(float(roc_auc_score(truth, np.r_[fake, real])), 4)


def clip_starts(frames: Frames) -> list[np.ndarray]:
    """The positions of each clip's frames that have a face."""
    names, first = np.unique(frames.clip, return_index=True)
    order = np.argsort(first)
    bounds = [*np.sort(first), len(frames)]
    parts = [np.arange(bounds[i], bounds[i + 1]) for i in range(len(order))]
    return [p[frames.found[p]] for p in parts]


def frame_report(frames: Frames, logits: np.ndarray) -> dict:
    """Which kinds of moments does the model tell apart?"""
    usable = frames.found & ~frames.edge
    fake = usable & (frames.label == 1)
    altered = np.isin(frames.kind, ["video", "video_and_audio"])
    untouched = usable & altered & (frames.label == 0)
    real, audio = usable & (frames.kind == "real"), usable & (frames.kind == "audio")
    return {
        "altered_vs_real_clips": auc(logits[fake], logits[real]),
        "altered_vs_other_moments_of_the_same_clips": auc(logits[fake], logits[untouched]),
        # Both sides were saved again when the dataset was made, so only the face can differ.
        "altered_vs_audio_only_clips": auc(logits[fake], logits[audio]),
        # Both sides are real pictures. Far from 0.5 would mean the file, not the face, is judged.
        "control_untouched_moments_vs_real_clips": auc(logits[untouched], logits[real]),
        "control_audio_only_clips_vs_real_clips": auc(logits[audio], logits[real]),
    }


def clip_table(frames: Frames, logits: np.ndarray, step: int, combine) -> tuple:
    parts = [p for p in clip_starts(frames) if len(p)]
    values = np.array([combine(logits[p[::step]]) for p in parts])
    kinds = np.array([frames.kind[p[0]] for p in parts])
    groups = np.array([frames.group[p[0]] for p in parts])
    return values, kinds, groups


def clip_metrics(values: np.ndarray, kinds: np.ndarray, high: float, low: float) -> dict:
    fake = np.isin(kinds, ["video", "video_and_audio"])
    return {
        "roc_auc": auc(values[fake], values[~fake]),
        "flagged": {str(k): round(float((values[kinds == k] > high).mean()), 4)
                    for k in np.unique(kinds)},
        "called_real": {str(k): round(float((values[kinds == k] < low).mean()), 4)
                        for k in np.unique(kinds)},
        "clips": {str(k): int((kinds == k).sum()) for k in np.unique(kinds)},
    }  # fmt: skip


def interval(values, kinds, groups, rounds: int = 300) -> list[float]:
    """95% bootstrap interval of the ROC-AUC, resampling a real clip together with its fakes."""
    rng = np.random.default_rng(0)
    fake = np.isin(kinds, ["video", "video_and_audio"])
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    results = []
    for _ in range(rounds):
        index = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        x, f = values[index], fake[index]
        results.append(auc(x[f], x[~f]))
    return [round(float(v), 4) for v in np.percentile(results, [2.5, 97.5])]


def long_real_videos(frames: Frames, logits: np.ndarray, step: int, combine) -> dict:
    """Scores of imitated longer real videos, made by joining random real clips.

    The result of a video depends on its most suspicious moments, and a longer video has more
    moments that can look suspicious by chance.
    """
    clips = [p[::step] for p in clip_starts(frames) if len(p) and frames.kind[p[0]] == "real"]
    rng, scores = np.random.default_rng(0), {}
    for seconds in LENGTHS:
        count, scores[seconds] = round(seconds * RATE / step), []
        for _ in range(1500):
            joined: list[float] = []
            while len(joined) < count:
                joined += logits[clips[rng.integers(len(clips))]].tolist()
            scores[seconds].append(combine(np.array(joined[:count])))
    return {seconds: np.array(values) for seconds, values in scores.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--reuse", action="store_true", help="use the scores of the last run")
    args = parser.parse_args()
    settings = get_settings()
    device = select_device(settings.device)
    root, folder = settings.data_dir / "lav-df", settings.model_dir / args.name
    model = None if args.reuse else load_model(folder, device)
    saved = np.load(folder / "lavdf_logits.npz") if args.reuse else None
    data, logits = {}, {}
    for split in ("dev", "test"):
        frames = Frames(root, split)
        if saved:
            data[split], logits[split] = frames, saved[split]
            continue
        found = np.flatnonzero(frames.found)
        scores = np.full(len(frames), np.nan)
        scores[found], _ = score_frames(model, frames, found, device)
        data[split], logits[split] = frames, scores
        print(split, len(found), "frames scored", flush=True)
    if not saved:
        np.savez_compressed(folder / "lavdf_logits.npz", **logits)

    choices = {}
    for rate, step in STEPS.items():
        for name, combine in COMBINE.items():
            values, kinds, _ = clip_table(data["dev"], logits["dev"], step, combine)
            fake = np.isin(kinds, ["video", "video_and_audio"])
            choices[f"{rate} {name}"] = auc(values[fake], values[~fake])
    best = max(choices, key=choices.get)
    step, combine = STEPS[best.split()[0]], COMBINE[best.split()[1]]
    values, kinds, _ = clip_table(data["dev"], logits["dev"], step, combine)
    fake = np.isin(kinds, ["video", "video_and_audio"])
    high = threshold_at_fpr(values[~fake], 0.01)
    low = min(high, float(np.quantile(values[fake], MISSED_FAKES)))
    fit = LogisticRegression(alpha=1e-6, class_weight="balanced").fit(values[:, None], fake)
    temperature = 1 / float(fit.coef_[0, 0])
    bias = -float(fit.intercept_[0]) * temperature
    # Never call a video real when its own probability says an alteration is more likely.
    low = min(low, bias)
    # At most 1% false alarms for every length, so longer videos get a stricter limit.
    by_length = {
        seconds: max(high, threshold_at_fpr(scores, 0.01))
        for seconds, scores in long_real_videos(data["dev"], logits["dev"], step, combine).items()
    }
    write_json(
        folder / "calibration.json",
        {
            "temperature": temperature,
            "bias": bias,
            "logit_threshold": high,
            "logit_threshold_by_seconds": by_length,
            "authentic_logit_threshold": low,
            "combine": best.split()[1],
            "step": step,
        },
    )
    report = {
        "chosen_on_dev": best,
        "dev_roc_auc_by_choice": choices,
        "dev_moments": frame_report(data["dev"], logits["dev"]),
        "test_moments": frame_report(data["test"], logits["test"]),
    }
    values, kinds, groups = clip_table(data["test"], logits["test"], step, combine)
    report["test_videos"] = clip_metrics(values, kinds, high, low)
    report["test_videos"]["roc_auc_ci95"] = interval(values, kinds, groups)
    joined = long_real_videos(data["test"], logits["test"], step, combine)
    report["test_imitated_long_real_videos_flagged"] = {
        str(seconds): {
            "one_limit": round(float((scores > high).mean()), 4),
            "limit_by_length": round(float((scores > by_length[seconds]).mean()), 4),
        }
        for seconds, scores in joined.items()
    }
    write_json(REPO_ROOT / "experiments" / args.name / "lavdf.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
