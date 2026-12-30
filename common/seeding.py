"""Reproducible random state."""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (all devices).

    Some GPU operations stay nondeterministic, so repeated runs can still differ slightly.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
