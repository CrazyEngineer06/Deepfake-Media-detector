"""Does a temporal model see the altered face, or only the joins around the altered piece?

Usage: uv run python -m detectors.video.check_temporal configs/video_temporal.yaml gru dev

- inside_only: the model gets nothing but the inside of an altered piece, without its start and
  end. This is also what a video looks like that was altered from beginning to end.
- moved_piece: a short piece of an unaltered clip is moved within the clip. Nothing was altered,
  but there are joins like those around an altered piece.
- catch_30_s: an altered clip hidden between real ones, 30 seconds in all. The limit is set on
  dev videos of the same kind, so that every model gives 1% false alarms there.
- cuts: real clips joined into one video. A real video with ordinary cuts must not be flagged.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from common.config import REPO_ROOT, get_settings
from common.device import select_device
from detectors.image.train import write_json
from detectors.video.evaluate_lavdf import COMBINE, auc
from detectors.video.temporal import TemporalHead
from detectors.video.train_temporal import Clips, frame_report, move_piece, score_clips
from evaluation.metrics import threshold_at_fpr

SECONDS = 30
VIDEOS = 600


@torch.inference_mode()
def score_orders(model, clips: Clips, orders: list[np.ndarray], device) -> list[np.ndarray]:
    """Logits for any sequences of frames, also ones that mix clips."""
    model.eval()
    results = []
    for i in range(0, len(orders), 64):
        group = orders[i : i + 64]
        logits = model(*clips.batch(group, device)).float().cpu().numpy()
        results += [logits[k, : len(o)] for k, o in enumerate(group)]
    return results


def insides(clips: Clips) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The inside of each altered piece, and pieces of audio-only clips with the same lengths."""
    frames, altered = clips.frames, []
    for part in clips.parts:
        inside = (frames.label[part] == 1) & ~frames.edge[part]
        edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0]))
        altered += [part[a:b] for a, b in edges.reshape(-1, 2) if b - a >= 3]
    rng = np.random.default_rng(0)
    audio = [p for p in clips.parts if frames.kind[p[0]] == "audio" and len(p) > 40]
    untouched = []
    for piece in altered:
        part = audio[rng.integers(len(audio))]
        start = rng.integers(len(part) - min(len(piece), len(part)) + 1)
        untouched.append(part[start : start + len(piece)])
    return altered, untouched


def joined_real(clips: Clips) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    real = [p for p in clips.parts if clips.frames.kind[p[0]] == "real"]
    videos = []
    for _ in range(VIDEOS):
        order = np.concatenate([real[i] for i in rng.permutation(len(real))[:30]])
        videos.append(order[: round(SECONDS * 12.5)])
    return videos


def hidden_altered(clips: Clips) -> list[np.ndarray]:
    """Each altered clip at a random place between real clips, cut to 30 seconds."""
    rng, kinds, size = np.random.default_rng(1), clips.frames.kind, round(SECONDS * 12.5)
    real = [p for p in clips.parts if kinds[p[0]] == "real"]
    videos = []
    for part in clips.parts:
        if (clips.frames.label[part] == 1).any():
            around = np.concatenate([real[i] for i in rng.permutation(len(real))[:30]])
            part = part[:size]
            before = int(rng.integers(size - len(part) + 1))
            videos.append(np.r_[around[:before], part, around[before : size - len(part)]])
    return videos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("kind")
    parser.add_argument("split", choices=("dev", "test"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = get_settings()
    device = select_device(settings.device)
    root, frame_folder = settings.data_dir / "lav-df", settings.model_dir / config["frame_model"]
    clips = Clips(root, args.split, frame_folder, device)
    dev = clips if args.split == "dev" else Clips(root, "dev", frame_folder, device)
    dev_videos, hidden = joined_real(dev), hidden_altered(clips)
    folder = REPO_ROOT / "experiments" / config["name"]
    known = json.loads((folder / "dev.json").read_text(encoding="utf-8"))["runs"]
    altered, untouched = insides(clips)
    videos = joined_real(clips)
    rng = np.random.default_rng(0)
    plain_clips = [p for p in clips.parts if clips.untouched[p].all()]
    moved = [move_piece(p, clips.untouched, rng) for p in plain_clips]

    def highest(pieces: list[np.ndarray]) -> np.ndarray:
        return np.array([p.max() for p in pieces])

    def flagged(scores: list[np.ndarray], run: dict) -> float:
        combine = COMBINE[run["combine"]]
        return round(float(np.mean([combine(s) > run["limit"] for s in scores])), 4)

    def catch(score, run: dict) -> dict:
        """score(clips, orders) gives the logits of each video."""
        combine = COMBINE[run["combine"]]
        limit = threshold_at_fpr(np.array([combine(s) for s in score(dev, dev_videos)]), 0.01)
        altered_values = np.array([combine(s) for s in score(clips, hidden)])
        real_values = np.array([combine(s) for s in score(clips, videos)])
        return {
            "altered_flagged": round(float((altered_values > limit).mean()), 4),
            "real_flagged": round(float((real_values > limit).mean()), 4),
            "roc_auc": auc(altered_values, real_values),
        }

    plain = clips.logits
    report = {
        "pieces": len(altered),
        "median_frames_in_a_piece": float(np.median([len(p) for p in altered])),
        "frame_model": {
            "inside_only": auc(
                highest([plain[p] for p in altered]), highest([plain[p] for p in untouched])
            ),
            "real_30_s_flagged": flagged([plain[v] for v in videos], known["frame_model"]),
            "catch_30_s": catch(lambda c, o: [c.logits[v] for v in o], known["frame_model"]),
            "moments": frame_report(clips.frames, plain),
        },
    }
    for name in [f"{kind}_{s}" for kind in ("frame_only", args.kind) for s in config["seeds"]]:
        model = TemporalHead(name.rsplit("_", 1)[0], config["width"]).to(device)
        model.load_state_dict(
            load_file(settings.model_dir / config["name"] / f"{name}.safetensors")
        )
        whole = score_clips(model, clips, device)
        report[name] = {
            # The same pieces, scored with and without the rest of the clip around them.
            "inside_with_surroundings": auc(
                highest([whole[p] for p in altered]), highest([whole[p] for p in untouched])
            ),
            "inside_only": auc(
                highest(score_orders(model, clips, altered, device)),
                highest(score_orders(model, clips, untouched, device)),
            ),
            # The same 30 seconds of real video, without and with the cuts visible to the model.
            "real_30_s_flagged_cuts_hidden": flagged([whole[v] for v in videos], known[name]),
            "real_30_s_flagged": flagged(score_orders(model, clips, videos, device), known[name]),
            "catch_30_s": catch(
                lambda c, o, m=model: score_orders(m, c, o, device),
                known[name],
            ),
            "unaltered_clips_flagged": flagged([whole[p] for p in plain_clips], known[name]),
            "unaltered_clips_with_moved_piece_flagged": flagged(
                score_orders(model, clips, moved, device), known[name]
            ),
            "moments": frame_report(clips.frames, whole),
        }
    write_json(folder / f"joins_{args.split}.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
