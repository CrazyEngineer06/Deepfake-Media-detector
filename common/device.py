"""Device selection with CPU fallback."""

import logging

import torch

logger = logging.getLogger(__name__)


def select_device(preference: str = "auto") -> torch.device:
    """Return the device to use. Falls back to the CPU if CUDA is unavailable."""
    if preference not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"Unknown device preference: {preference!r}")
    if preference == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if preference == "cuda":
        logger.warning("CUDA was requested but is not available; using the CPU")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
