import cv2
import numpy as np
import pytest

from detectors.video.alignment import CROP, EYES, MOUTH, align
from detectors.video.blending import SHAPES, clean_pair, self_blend, soft_mask, training_pair
from detectors.video.frames import VideoError, sample_frames

POINTS = np.array([[120.0, 130], [180, 130], [150, 165], [128, 195], [172, 195]])


@pytest.fixture
def picture():
    """Smooth random colours, so that a small shift or blur changes something everywhere."""
    noise = np.random.default_rng(0).integers(0, 256, (40, 40, 3), dtype=np.uint8)
    return cv2.resize(noise, (300, 300), interpolation=cv2.INTER_CUBIC)


def write_video(path, frames=30, rate=10, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), rate, size)
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((size[1], size[0], 3), index * 8 % 256, np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("angle", [0, 40, -90])
def test_faces_are_turned_upright(angle):
    turn = cv2.getRotationMatrix2D((150, 150), angle, 0.8)
    points = POINTS @ turn[:, :2].T + turn[:, 2]
    canvas = np.zeros((300, 300, 3), np.uint8)
    for point, colour in ((points[:2].mean(0), (255, 0, 0)), (points[3:].mean(0), (0, 255, 0))):
        cv2.circle(canvas, tuple(int(v) for v in np.round(point)), 5, colour, -1)
    crop = align(canvas, points)
    assert crop.shape == (CROP, CROP, 3)
    for channel, wanted in ((0, EYES), (1, MOUTH)):
        rows, columns = np.nonzero(crop[..., channel] > 128)
        np.testing.assert_allclose([columns.mean(), rows.mean()], wanted * CROP, atol=2.5)


def test_a_blend_changes_the_face_and_nothing_else(picture):
    for seed in range(20):
        real, fake, mask = self_blend(picture, POINTS, np.random.default_rng(seed))
        changed = np.abs(real.astype(int) - fake).max(axis=2)
        assert changed[mask == 0].max() == 0
        assert changed[mask > 0.9].mean() > 1
        assert mask[:20].max() < 0.01  # the background at the top stays out


def test_every_mask_shape_occurs():
    rng = np.random.default_rng(0)
    assert {soft_mask(POINTS, (300, 300), rng)[1] for _ in range(100)} == set(SHAPES)


def test_the_real_copy_is_changed_as_often_as_the_face(picture):
    changed = [
        not np.array_equal(self_blend(picture, POINTS, np.random.default_rng(s))[0], picture)
        for s in range(200)
    ]
    assert 0.4 < np.mean(changed) < 0.6


def test_pairs_share_everything_except_the_blend(picture):
    flat = np.full_like(picture, 128)  # nothing to see: a blend changes only colour here
    real, fake = training_pair(picture, POINTS, 3)
    assert real.shape == fake.shape == (CROP, CROP, 3)
    again = training_pair(picture, POINTS, 3)
    assert np.array_equal(real, again[0]) and np.array_equal(fake, again[1])
    real, fake = clean_pair(flat, POINTS, 1)
    assert np.array_equal(real[:5], fake[:5])


def test_frames_are_sampled_at_a_fixed_rate(tmp_path):
    frames = list(sample_frames(write_video(tmp_path / "a.mp4"), per_second=4))
    times = [t for t, _ in frames]
    np.testing.assert_allclose(times, np.arange(12) / 4, atol=0.06)
    assert frames[0][1].shape == (48, 64, 3)
    brightness = [f.mean() for _, f in frames]
    assert brightness == sorted(brightness)


def test_a_slow_video_gives_every_frame_once(tmp_path):
    video = write_video(tmp_path / "a.mp4", frames=6, rate=2)
    assert len(list(sample_frames(video, per_second=4))) == 6


def test_bad_videos_are_refused(tmp_path):
    (tmp_path / "text.mp4").write_bytes(b"not a video")
    with pytest.raises(VideoError):
        list(sample_frames(tmp_path / "text.mp4"))
    with pytest.raises(VideoError, match="longer"):
        list(sample_frames(write_video(tmp_path / "long.mp4"), max_seconds=2))
