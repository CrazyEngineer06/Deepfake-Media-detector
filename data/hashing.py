"""Perceptual hashing, JPEG quality estimation and near-duplicate groups."""

import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Luminance table from the JPEG standard, in the natural (row by row) order Pillow returns.
_STANDARD_LUMA = np.array(
    [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55]
    + [14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62]
    + [18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92]
    + [49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
)


def jpeg_quality(image: Image.Image) -> int | None:
    """Closest standard quality (1-100) for a JPEG, or None for other formats."""
    tables = getattr(image, "quantization", None)
    if image.format != "JPEG" or not tables:
        return None
    qualities = np.arange(1, 101)
    scales = np.where(qualities < 50, 5000 // qualities, 200 - 2 * qualities)
    candidates = np.clip((_STANDARD_LUMA * scales[:, None] + 50) // 100, 1, 255)
    distance = np.abs(candidates - np.array(tables[0])).sum(axis=1)
    return int(qualities[distance.argmin()])


def perceptual_hash(image: Image.Image) -> int:
    """64-bit hash of the coarse image structure; similar images differ in few bits."""
    small = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(small, dtype=np.float64), norm="ortho")[:8, :8].ravel()
    bits = low > np.median(low[1:])  # ignore overall brightness when choosing the threshold
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def near_duplicate_groups(hashes: np.ndarray, max_distance: int, chunk: int = 1000) -> np.ndarray:
    """Label images so that those linked by a small hash distance share a group."""
    hashes = hashes.astype(np.uint64)
    rows, columns = [], []
    for start in range(0, len(hashes), chunk):
        block = hashes[start : start + chunk, None] ^ hashes[None, start:]
        i, j = np.nonzero(np.bitwise_count(block) <= max_distance)
        rows.append(i + start)
        columns.append(j + start)
    i, j = np.concatenate(rows), np.concatenate(columns)
    graph = coo_matrix((np.ones(len(i), dtype=bool), (i, j)), shape=(len(hashes),) * 2)
    return connected_components(graph, directed=False)[1]
