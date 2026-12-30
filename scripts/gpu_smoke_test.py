"""Train ViT-Small for a few steps on random data and record speed and peak memory.

This checks that the training stack works; it says nothing about detection accuracy.
Usage: uv run python -m scripts.gpu_smoke_test --device cuda --batch-size 16
"""

import argparse
import json
import math
import time
from pathlib import Path

import timm
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from common.device import describe_device, select_device
from common.seeding import seed_everything


def run_smoke_test(preference: str, batch_size: int, steps: int) -> dict:
    seed_everything(0)
    device = select_device(preference)
    on_gpu = device.type == "cuda"
    use_bf16 = on_gpu and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=1).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.05)
    scaler = torch.amp.GradScaler(device.type, enabled=on_gpu and not use_bf16)
    images = torch.randn(batch_size, 3, 224, 224, device=device)
    labels = torch.randint(0, 2, (batch_size, 1), device=device).float()

    if on_gpu:
        torch.cuda.reset_peak_memory_stats(device)
    step_seconds = []
    for _ in range(steps):
        start = time.perf_counter()
        with torch.autocast(device.type, dtype=dtype, enabled=on_gpu):
            loss = binary_cross_entropy_with_logits(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        optimiser.zero_grad(set_to_none=True)
        loss_value = loss.item()  # also waits for the GPU to finish
        step_seconds.append(time.perf_counter() - start)
        if not math.isfinite(loss_value):
            raise RuntimeError(f"Loss is not finite: {loss_value}")

    return {
        "model": "vit_small_patch16_224",
        "torch": torch.__version__,
        "device": device.type,
        "device_name": describe_device(device),
        "precision": str(dtype).removeprefix("torch.") if on_gpu else "float32",
        "batch_size": batch_size,
        "steps": steps,
        "first_step_seconds": round(step_seconds[0], 3),
        "last_step_seconds": round(step_seconds[-1], 3),
        "peak_vram_allocated_mib": (
            round(torch.cuda.max_memory_allocated(device) / 2**20) if on_gpu else None
        ),
        "peak_vram_reserved_mib": (
            round(torch.cuda.max_memory_reserved(device) / 2**20) if on_gpu else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--output", type=Path, help="also write the result to this JSON file")
    args = parser.parse_args()

    text = json.dumps(run_smoke_test(args.device, args.batch_size, args.steps), indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
