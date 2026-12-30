import numpy as np
import pytest
from scipy.special import expit

from evaluation.metrics import (
    all_metrics,
    expected_calibration_error,
    fit_temperature,
    threshold_at_fpr,
    with_confidence,
)


@pytest.fixture
def calibrated():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 2, 20000)
    return logits, (rng.random(20000) < expit(logits)).astype(int)


def test_temperature_undoes_overconfidence(calibrated):
    logits, labels = calibrated
    assert fit_temperature(logits * 3, labels) == pytest.approx(3, rel=0.05)


def test_calibration_error_is_low_only_when_calibrated(calibrated):
    logits, labels = calibrated
    assert expected_calibration_error(expit(logits), labels) < 0.02
    assert expected_calibration_error(expit(logits * 3), labels) > 0.08


def test_threshold_keeps_the_false_positive_rate_at_the_target():
    real = np.random.default_rng(0).normal(size=1000)
    assert (real > threshold_at_fpr(real, 0.01)).mean() == pytest.approx(0.01)


def test_metrics_on_a_small_known_case():
    logits, labels = np.array([-2.0, 1.0, -1.0, 3.0]), np.array([0, 0, 1, 1])
    result = all_metrics(logits, labels, temperature=1.0, threshold=0.0)
    assert result["roc_auc"] == 0.75
    for name in ("false_positive_rate", "recall", "precision", "f1", "accuracy"):
        assert result[name] == 0.5


def test_confidence_interval_contains_the_estimate(calibrated):
    logits, labels = (values[:500] for values in calibrated)
    result = with_confidence(lambda x, y: all_metrics(x, y, 1.0, 0.0), logits, labels, rounds=50)
    low, high = result["roc_auc"]["ci95"]
    assert low < result["roc_auc"]["value"] < high
