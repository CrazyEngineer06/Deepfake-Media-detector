import numpy as np
import pytest
import torch
from pydantic import ValidationError

from common.config import Settings
from common.device import select_device
from common.seeding import seed_everything


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("DFD_DEVICE", "cpu")
    monkeypatch.setenv("DFD_MAX_REQUEST_BYTES", "123")
    settings = Settings(_env_file=None)
    assert settings.device == "cpu"
    assert settings.max_request_bytes == 123


def test_invalid_setting_is_rejected(monkeypatch):
    monkeypatch.setenv("DFD_DEVICE", "toaster")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_password_is_not_shown():
    assert "hunter2" not in repr(Settings(_env_file=None, db_password="hunter2"))


@pytest.mark.parametrize("preference", ["auto", "cuda"])
def test_device_falls_back_to_cpu(monkeypatch, preference):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device(preference).type == "cpu"


def test_cpu_preference_wins_over_an_available_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert select_device("cpu").type == "cpu"


def test_unknown_device_is_rejected():
    with pytest.raises(ValueError):
        select_device("toaster")


def test_seeding_repeats_random_values():
    seed_everything(7)
    first = (np.random.rand(3), torch.rand(3))
    seed_everything(7)
    np.testing.assert_array_equal(first[0], np.random.rand(3))
    assert torch.equal(first[1], torch.rand(3))
