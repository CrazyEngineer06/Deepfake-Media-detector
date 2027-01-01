"""The face crops made by data.extract_lav_df: loading, cropping and scoring."""

from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset

from data.extract_lav_df import SIDE, ZOOM
from detectors.video.alignment import CROP
from detectors.video.blending import damage

NATURAL = SIDE * ZOOM  # side of the part of a stored crop that the model normally sees


class Frames:
    """The columns of every stored frame of one split, in time order within each clip."""

    def __init__(self, root: Path, split: str) -> None:
        files = sorted((root / "faces").glob(f"{split}-*.parquet"))
        tables, bins, shards = [], [], []
        for number, file in enumerate(files):
            tables.append(pq.read_table(file))
            bins.append(str(file.with_suffix(".bin")))
            shards.append(np.full(len(tables[-1]), number))
        table = pa.concat_tables(tables)
        self.bins, self.shard = bins, np.concatenate(shards)
        for name in ("clip", "group", "kind"):
            setattr(self, name, np.array(table[name].to_pylist()))
        for name in ("time", "label", "edge", "offset", "length"):
            setattr(self, name, table[name].to_numpy())
        self.found = self.length > 0

    def __len__(self) -> int:
        return len(self.time)


class CropDataset(Dataset):
    """uint8 crops (3 x 224 x 224) of chosen frames."""

    def __init__(self, frames: Frames, index: np.ndarray, training: bool = False) -> None:
        self.bins, self.training = frames.bins, training
        self.shard, self.label = frames.shard[index], frames.label[index]
        self.offset, self.length = frames.offset[index], frames.length[index]
        self.files: dict[int, np.memmap] = {}

    def __len__(self) -> int:
        return len(self.offset)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, float]:
        shard = int(self.shard[i])
        if shard not in self.files:  # opened inside each worker process
            self.files[shard] = np.memmap(self.bins[shard], np.uint8, "r")
        data = self.files[shard][self.offset[i] : self.offset[i] + self.length[i]]
        crop = cv2.imdecode(np.asarray(data), cv2.IMREAD_COLOR)[:, :, ::-1]
        side, shift = NATURAL, np.zeros(2)
        if self.training:
            rng = np.random.default_rng(int(torch.randint(2**62, (1,))))
            side = rng.uniform(0.82, 1.0) * SIDE
            shift = rng.uniform(-0.5, 0.5, 2) * (SIDE - side)
        left, top = np.round((SIDE - side) / 2 + shift).astype(int)
        side = round(side)
        crop = crop[top : top + side, left : left + side]
        crop = cv2.resize(crop, (CROP, CROP), interpolation=cv2.INTER_LINEAR)
        if self.training:
            crop = damage(crop, rng)
        return torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1), float(self.label[i])


@torch.inference_mode()
def score_frames(
    model, frames: Frames, index: np.ndarray, device: torch.device, features: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    """The logit of each chosen frame and, if wanted, the features behind it."""
    loader = DataLoader(CropDataset(frames, index), batch_size=128, num_workers=4, pin_memory=True)
    model.eval()
    logits, kept = [], []
    for images, _ in loader:
        images = (images.to(device, non_blocking=True).float() - model.mean) / model.std
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            hidden = model.backbone.forward_head(
                model.backbone.forward_features(images), pre_logits=True
            )
            logits.append(model.backbone.get_classifier()(hidden).float().squeeze(1).cpu())
        if features:
            kept.append(hidden.half().cpu())
    return torch.cat(logits).numpy(), torch.cat(kept).numpy() if features else None
