"""Calibration and classification metrics shared by all modalities. Label 1 means generated."""

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import roc_auc_score


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Single number that, dividing the logits, minimises the log loss."""
    signs = np.where(labels == 1, 1.0, -1.0)

    def log_loss(log_temperature: float) -> float:
        return float(np.logaddexp(0, -signs * logits / np.exp(log_temperature)).mean())

    return float(np.exp(minimize_scalar(log_loss, bounds=(-4, 4), method="bounded").x))


def threshold_at_fpr(real_logits: np.ndarray, target: float) -> float:
    """Lowest threshold that flags at most the target share of real items (flag when above)."""
    ordered = np.sort(real_logits)[::-1]
    return float(ordered[int(np.floor(target * len(ordered)))])


def expected_calibration_error(p: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    index = np.minimum((p * bins).astype(int), bins - 1)
    return float(
        sum(
            abs(p[index == b].mean() - labels[index == b].mean()) * (index == b).mean()
            for b in np.unique(index)
        )
    )


def all_metrics(
    logits: np.ndarray, labels: np.ndarray, temperature: float, threshold: float
) -> dict[str, float]:
    p, real, fake = expit(logits / temperature), logits[labels == 0], logits[labels == 1]
    flagged = logits > threshold
    true_positives = int((flagged & (labels == 1)).sum())
    return {
        "roc_auc": float(roc_auc_score(labels, logits)),
        "recall_at_1pct_fpr": float((fake > threshold_at_fpr(real, 0.01)).mean()),
        "false_positive_rate": float((real > threshold).mean()),
        "recall": float((fake > threshold).mean()),
        "precision": true_positives / max(1, int(flagged.sum())),
        "f1": 2 * true_positives / max(1, int(flagged.sum()) + len(fake)),
        "accuracy": float((flagged == labels).mean()),
        "brier": float(((p - labels) ** 2).mean()),
        "ece": expected_calibration_error(p, labels),
        "brier_uncalibrated": float(((expit(logits) - labels) ** 2).mean()),
        "ece_uncalibrated": expected_calibration_error(expit(logits), labels),
    }


def with_confidence(
    compute: Callable[[np.ndarray, np.ndarray], dict[str, float]],
    logits: np.ndarray,
    labels: np.ndarray,
    rounds: int = 500,
) -> dict[str, dict]:
    """Add 95% bootstrap intervals, resampling each class separately."""
    rng = np.random.default_rng(0)
    classes = [np.flatnonzero(labels == value) for value in (0, 1)]
    samples = []
    for _ in range(rounds):
        index = np.concatenate([rng.choice(c, len(c)) for c in classes])
        samples.append(compute(logits[index], labels[index]))
    result = {}
    for name, value in compute(logits, labels).items():
        low, high = np.percentile([s[name] for s in samples], [2.5, 97.5])
        result[name] = {"value": round(value, 4), "ci95": [round(low, 4), round(high, 4)]}
    return result
