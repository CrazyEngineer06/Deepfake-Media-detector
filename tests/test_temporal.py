"""The temporal models: padding must not matter, order must matter only where it should."""

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from detectors.video.inference import AlteredFaceVideoDetector
from detectors.video.temporal import FEATURES, KINDS, TemporalHead
from detectors.video.train_temporal import Clips, hide_joins, move_piece, score_clips

CPU = torch.device("cpu")


def fake_clips(lengths: list[int]) -> Clips:
    clips = Clips.__new__(Clips)
    total = sum(lengths)
    ends = np.cumsum(lengths)
    clips.frames = np.zeros(total)
    clips.parts = [np.arange(e - n, e) for n, e in zip(lengths, ends, strict=True)]
    clips.row = np.arange(total)
    clips.x = np.random.default_rng(0).normal(size=(total, FEATURES + 1)).astype(np.float16)
    return clips


@pytest.mark.parametrize("kind", KINDS)
def test_padding_does_not_change_scores(kind: str) -> None:
    torch.manual_seed(0)
    model, clips = TemporalHead(kind).eval(), fake_clips([5, 20])
    together = score_clips(model, clips, CPU)
    alone = model(*clips.batch([clips.parts[0]], CPU)).detach().numpy()[0]
    assert np.isfinite(together).all()
    np.testing.assert_allclose(together[:5], alone, atol=1e-4)


@pytest.mark.parametrize("kind", KINDS)
def test_only_the_control_ignores_order(kind: str) -> None:
    torch.manual_seed(0)
    model, clips = TemporalHead(kind), fake_clips([30, 40])
    right = score_clips(model, clips, CPU)
    for order in ("shuffled", "backwards"):
        other = score_clips(model, clips, CPU, order)
        assert np.allclose(right, other, atol=1e-4) == (kind == "frame_only")


def test_the_held_back_training_groups_are_new() -> None:
    from data import extract_lav_df as lav

    rows = []
    for i in range(12):
        base = {"split": "train", "modify_audio": False}
        rows.append({**base, "file": f"r{i}", "original": None, "modify_video": False})
        rows.append({**base, "file": f"v{i}", "original": f"r{i}", "modify_video": True})
    sizes = SimpleNamespace(train=5, head=4)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lav, "GROUPS", vars(sizes))
        train = {c["group"] for c in lav.choose(rows, "train")}
        head = lav.choose(rows, "head")
    assert len(train) == 5
    assert len({c["group"] for c in head}) == 4
    assert not train & {c["group"] for c in head}
    assert {c["kind"] for c in head} == {"video"}


def test_moving_a_piece_keeps_every_frame_and_never_moves_altered_ones() -> None:
    rng, order = np.random.default_rng(0), np.arange(60)
    results = [move_piece(order, np.ones(60, bool), rng) for _ in range(50)]
    assert all(np.array_equal(np.sort(r), order) for r in results)
    assert any(not np.array_equal(r, order) for r in results)
    assert np.array_equal(move_piece(order, np.zeros(60, bool), rng), order)


def test_hiding_joins_always_leaves_frames() -> None:
    clips = fake_clips([1, 3, 40, 90])
    label = np.zeros(134, int)
    label[60:70] = 1
    clips.frames = SimpleNamespace(label=label, edge=np.zeros(134, bool))
    clips.untouched = label == 0
    rng = np.random.default_rng(0)
    made = [hide_joins(clips.parts[i % 4], clips, rng) for i in range(2000)]
    assert min(map(len, made)) >= 1
    assert any(len(m) == 10 and label[m].all() for m in made)


@pytest.mark.parametrize(
    ("frame", "together", "band"),
    [
        (0.0, -5.0, "likely_authentic"),
        (0.0, 1.0, "likely_manipulated"),
        (0.0, -1.0, "inconclusive"),
        (3.0, -5.0, "inconclusive"),  # the frame model has doubts, so never "no signs"
    ],
)
def test_no_signs_needs_both_models(monkeypatch, frame, together, band) -> None:
    from detectors.video import inference

    detector = AlteredFaceVideoDetector.__new__(AlteredFaceVideoDetector)
    detector.step, detector.combine, detector.version = 1, np.max, "test"
    detector.temperature, detector.bias = 1.0, -1.0
    detector.low, detector.high, detector.by_length = -2.0, 0.0, [(30.0, 0.0)]
    detector.frame_low, detector.lock = 2.0, threading.Lock()
    detector.finder = SimpleNamespace(find=lambda image: [(np.array([0, 0, 99, 99]), None)])
    detector.score = lambda crops: np.full((len(crops), FEATURES + 1), frame)
    detector.in_context = lambda scored: np.full(len(scored), together)
    monkeypatch.setattr(inference, "model_crop", lambda image, points: image)
    monkeypatch.setattr(
        inference, "sample_frames", lambda path, rate: ((i / 12.5, None) for i in range(100))
    )
    result = detector.detect(Path("x.mp4"))
    assert result.band == band
    assert len(result.explanation["timeline"]) == 100
