"""Rows of the text manifest, random passages for training and fixed prefixes for testing."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SHORTEST, LONGEST = 20, 250  # words in a training passage


def load_rows(root: Path, split: str) -> list[dict]:
    return pq.read_table(root / "manifest.parquet", filters=[("split", "=", split)]).to_pylist()


def random_passage(text: str, rng: np.random.Generator) -> str:
    """A passage of random length and position, so that length and endings say little."""
    words = text.split()
    wanted = round(float(np.exp(rng.uniform(np.log(SHORTEST), np.log(LONGEST)))))
    start = int(rng.integers(max(1, len(words) - wanted + 1)))
    return " ".join(words[start : start + wanted])


def balanced_passages(rows: list[dict], rng: np.random.Generator) -> tuple[list[str], np.ndarray]:
    """Every human text once, and as many AI texts, spread evenly over the generators."""
    human = [r for r in rows if r["label"] == 0]
    names = sorted({r["generator"] for r in rows if r["label"] == 1})
    chosen = list(human)
    for index, name in enumerate(names):
        pool = [r for r in rows if r["generator"] == name]
        count = len(human) // len(names) + (index < len(human) % len(names))
        chosen += [pool[i] for i in rng.permutation(len(pool))[:count]]
    chosen = [chosen[i] for i in rng.permutation(len(chosen))]
    return [random_passage(r["text"], rng) for r in chosen], np.array([r["label"] for r in chosen])


def labels(rows: list[dict]) -> np.ndarray:
    return np.array([r["label"] for r in rows])
