import pytest
import torch

from scripts.gpu_smoke_test import run_smoke_test


def test_training_step_on_cpu():
    result = run_smoke_test("cpu", batch_size=2, steps=1)
    assert result["device"] == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_training_step_on_gpu():
    result = run_smoke_test("cuda", batch_size=2, steps=1)
    assert result["device"] == "cuda"
    assert result["peak_vram_allocated_mib"] > 0
