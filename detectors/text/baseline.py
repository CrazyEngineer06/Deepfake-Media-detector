"""Simple models the transformer has to beat, and a check for shortcuts in the data.

Usage: uv run python -m detectors.text.baseline

"shortcut" sees only passage length and punctuation. "tfidf" sees words and word pairs.
"""

import json

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from common.config import REPO_ROOT, get_settings
from detectors.image.train import write_json
from detectors.text.dataset import balanced_passages, labels, load_rows, random_passage
from evaluation.metrics import threshold_at_fpr

MARKS = ".,;:!?'()"


def shape(texts: list[str]) -> np.ndarray:
    """Number of words and marks per word: nothing about what is written."""
    return np.array(
        [[np.log(len(t.split())), *(t.count(m) / len(t.split()) for m in MARKS)] for t in texts]
    )


def length(texts: list[str]) -> np.ndarray:
    return np.log([[len(t.split())] for t in texts])


def main() -> None:
    settings = get_settings()
    root = settings.data_dir / "raid"
    train = load_rows(root, "train")
    draws = [balanced_passages(train, np.random.default_rng([0, epoch])) for epoch in range(3)]
    texts = [t for draw in draws for t in draw[0]]
    truth = np.concatenate([draw[1] for draw in draws])
    models = {
        "length_only": make_pipeline(
            FunctionTransformer(length), StandardScaler(), LogisticRegression()
        ),
        "shortcut": make_pipeline(
            FunctionTransformer(shape), StandardScaler(), LogisticRegression()
        ),
        "tfidf": make_pipeline(
            TfidfVectorizer(
                ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True,
                token_pattern=r"\w+|[^\w\s]", dtype=np.float32,  # noqa: S106
            ),
            LogisticRegression(alpha=0.1, max_iter=1000),
        ),
    }  # fmt: skip
    held = load_rows(root, "validation")
    rng = np.random.default_rng(1)  # the transformer's validation passages
    passages, held_truth = [random_passage(r["text"], rng) for r in held], labels(held)
    result = {}
    for name, model in models.items():
        model.fit(texts, truth)
        logits = model.decision_function(passages)
        high = threshold_at_fpr(logits[held_truth == 0], 0.01)
        result[name] = {
            "roc_auc": round(float(roc_auc_score(held_truth, logits)), 4),
            "recall_at_1pct_fpr": round(float((logits[held_truth == 1] > high).mean()), 4),
        }
        print(name, json.dumps(result[name]), flush=True)
    folder = settings.model_dir / "text_generated_tfidf"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(models["tfidf"], folder / "model.joblib")
    write_json(REPO_ROOT / "experiments/text_generated_tfidf/training.json", result)


if __name__ == "__main__":
    main()
