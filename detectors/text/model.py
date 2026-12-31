"""The transformer: text to overlapping token windows, and windows to logits."""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as transformers_logging

WINDOW = 254  # tokens per window, plus the start and end tokens
STRIDE = 127
transformers_logging.set_verbosity_error()


def load_model(folder: Path, device: torch.device):
    """The tokenizer and a one-logit classifier from a local folder. Never goes online."""
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, num_labels=1, local_files_only=True, use_safetensors=True, dtype=torch.float32
    )
    return tokenizer, model.to(device)


def window_starts(length: int) -> list[int]:
    """Windows overlap by half. The last one ends with the text, so none is a short remainder."""
    if length <= WINDOW:
        return [0]
    return [*range(0, length - WINDOW, STRIDE), length - WINDOW]


def make_batch(tokenizer, windows: list[list[int]], device: torch.device) -> dict:
    longest = max(len(w) for w in windows) + 2
    ids = torch.full((len(windows), longest), tokenizer.pad_token_id)
    mask = torch.zeros_like(ids)
    for row, window in enumerate(windows):
        tokens = [tokenizer.cls_token_id, *window, tokenizer.sep_token_id]
        ids[row, : len(tokens)] = torch.tensor(tokens)
        mask[row, : len(tokens)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


def tokenize(tokenizer, texts: list[str]) -> list[list[int]]:
    return tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]


def score_windows(
    model, tokenizer, windows: list[list[int]], device: torch.device, batch_size: int = 32
) -> np.ndarray:
    """One logit per window, computed in order of length so that little padding is needed."""
    model.eval()
    order = np.argsort([len(w) for w in windows], kind="stable")
    logits = np.zeros(len(windows))
    for start in range(0, len(order), batch_size):
        index = order[start : start + batch_size]
        batch = make_batch(tokenizer, [windows[i] for i in index], device)
        with (
            torch.inference_mode(),
            torch.autocast("cuda", torch.float16, enabled=device.type == "cuda"),
        ):
            logits[index] = model(**batch).logits[:, 0].float().cpu().numpy()
    return logits


def score_texts(model, tokenizer, texts: list[str], device: torch.device) -> list[np.ndarray]:
    """The window logits of each text."""
    windows, owners = [], []
    for owner, tokens in enumerate(tokenize(tokenizer, texts)):
        for start in window_starts(len(tokens)):
            windows.append(tokens[start : start + WINDOW])
            owners.append(owner)
    logits = score_windows(model, tokenizer, windows, device)
    owners = np.array(owners)
    return [logits[owners == i] for i in range(len(texts))]
