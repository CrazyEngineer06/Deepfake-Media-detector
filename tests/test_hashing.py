import io

import numpy as np
import pytest
from PIL import Image

from data.hashing import jpeg_quality, near_duplicate_groups, perceptual_hash


def smooth_image(seed: int) -> Image.Image:
    noise = np.random.default_rng(seed).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(noise).resize((256, 256), Image.Resampling.BICUBIC)


def as_jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return Image.open(buffer)


@pytest.mark.parametrize("quality", [30, 50, 75, 96])
def test_jpeg_quality_is_recovered(quality):
    assert jpeg_quality(as_jpeg(smooth_image(0), quality)) == quality


def test_jpeg_quality_is_none_for_other_formats():
    assert jpeg_quality(smooth_image(0)) is None


def test_hash_survives_compression_and_resizing_but_separates_images():
    original = smooth_image(1)
    copy = as_jpeg(original.resize((200, 200)), 60)
    assert (perceptual_hash(original) ^ perceptual_hash(copy)).bit_count() <= 4
    assert (perceptual_hash(original) ^ perceptual_hash(smooth_image(2))).bit_count() > 10


def test_near_duplicates_are_grouped_across_chunks():
    hashes = np.array([0, 2**64 - 1, 0b1, 2**64 - 2, 0b11, 0xFFFFFFFF], dtype=np.uint64)
    groups = near_duplicate_groups(hashes, max_distance=1, chunk=2)
    assert groups[0] == groups[2] == groups[4]  # linked through the middle image
    assert groups[1] == groups[3]
    assert len(set(groups)) == 3
