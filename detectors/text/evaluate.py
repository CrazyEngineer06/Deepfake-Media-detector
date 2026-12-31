"""Score every test set, calibrate, choose the decision limits and write the report.

Usage: uv run python -m detectors.text.evaluate text_generated_distilroberta

Choices use validation data (how to combine windows, limits, shortest text), calibration data
(temperature) and the human half of "hc3_tuning" (upper limit). Test data is only reported.

The first version set the upper limit on RAID validation texts alone. The tests then showed far more
false alarms on unfamiliar kinds of writing, so a separate part of HC3 was added for this choice.
"""

import argparse
import json

import joblib
import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from common.config import REPO_ROOT, get_settings
from common.device import select_device
from data.build_raid_manifest import number
from detectors.image.train import write_json
from detectors.text.cleaning import GIVEAWAY, clean
from detectors.text.dataset import labels, load_rows
from detectors.text.model import load_model, score_texts
from evaluation.metrics import all_metrics, fit_temperature, threshold_at_fpr, with_confidence

LENGTHS = (25, 50, 75, 100, 150, 200)
COMBINE = {
    "mean": lambda x: x.mean(),
    "median": lambda x: np.median(x),
    "max": lambda x: x.max(),
    "top_half": lambda x: np.sort(x)[len(x) // 2 :].mean(),
}
MISSED_AI = 0.02  # share of validation AI texts allowed below the "authentic" limit
MIN_ROC_AUC = 0.95  # texts are judged from the shortest tested length that reaches this
HC3_PER_CLASS = 2000
CURVE_AI_TEXTS = 2000
ATTACKED_TEXTS = 3000  # per attack


def first_words(text: str, count: int) -> str:
    return " ".join(text.split()[:count])


def load_hc3(path, tuning: bool) -> list[dict]:
    """Human and ChatGPT answers of at least 50 words, cleaned like all other text.

    Each question belongs either to the tuning part or to the test part.
    """
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if (number("hc3", clean(item["question"]).lower()) % 2 == 0) != tuning:
                continue
            for label, key in enumerate(("human_answers", "chatgpt_answers")):
                for answer in item[key][:1]:
                    text = clean(answer)
                    if len(text.split()) >= 50 and not (label and GIVEAWAY.search(answer)):
                        rows.append(
                            {
                                "label": label,
                                "generator": "chatgpt" if label else "human",
                                "domain": item["source"],
                                "text": text,
                            }
                        )
    rng = np.random.default_rng(0)
    truth = labels(rows)
    index = np.concatenate(
        [rng.permutation(np.flatnonzero(truth == c))[:HC3_PER_CLASS] for c in (0, 1)]
    )
    return [rows[i] for i in index]


def shares(logits: np.ndarray, low: float, high: float) -> dict:
    return {
        "texts": len(logits),
        "called_authentic": round(float((logits < low).mean()), 4),
        "inconclusive": round(float(((logits >= low) & (logits <= high)).mean()), 4),
        "flagged_ai": round(float((logits > high).mean()), 4),
    }


def shares_by(rows: list[dict], logits: np.ndarray, low: float, high: float) -> dict:
    result: dict = {}
    for key in ("generator", "domain"):
        values = np.array([f"{'AI' if r['label'] else 'human'}: {r[key]}" for r in rows])
        result[key] = {str(v): shares(logits[values == v], low, high) for v in np.unique(values)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    settings = get_settings()
    root, folder = settings.data_dir / "raid", settings.model_dir / args.name
    device = select_device(settings.device)
    if (folder / "model.joblib").exists():
        simple = joblib.load(folder / "model.joblib")

        def score(texts):
            return [np.array([x]) for x in simple.decision_function(texts)]
    else:
        tokenizer, model = load_model(folder, device)

        def score(texts):
            return score_texts(model, tokenizer, texts, device)

    names = ("validation", "calibration", "test_seen", "test_unseen_llm", "test_unseen_domain")
    data = {name: load_rows(root, name) for name in names}
    human = [r for r in data["test_seen"] if r["label"] == 0]
    data["test_unseen_llm"] += human  # these generators are compared with the same human texts
    for name, tuning in (("hc3", False), ("hc3_tuning", True)):
        data[name] = load_hc3(settings.data_dir / "hc3" / "all.jsonl", tuning)
    if (root / "attacks.parquet").exists():
        attacked = pq.read_table(root / "attacks.parquet").to_pylist()
        for attack in sorted({r["attack"] for r in attacked}):
            found = [r for r in attacked if r["attack"] == attack]
            picked = np.random.default_rng(0).permutation(len(found))[:ATTACKED_TEXTS]
            data[f"attack_{attack}"] = [found[i] for i in picked] + human
    windows = {}
    for name, rows in data.items():
        windows[name] = score([r["text"] for r in rows])
        print(name, len(rows), flush=True)
    print("scored", {k: len(v) for k, v in windows.items()}, flush=True)

    truth = labels(data["validation"])
    long = np.array([len(w) > 1 for w in windows["validation"]])
    comparison = {}
    if long.any():
        for name, combine in COMBINE.items():
            values = np.array([combine(w) for w in windows["validation"]])
            comparison[name] = round(float(roc_auc_score(truth[long], values[long])), 4)
    chosen = max(comparison, key=comparison.get) if comparison else "mean"
    combine = COMBINE[chosen]
    logits = {name: np.array([combine(w) for w in ws]) for name, ws in windows.items()}

    # The same validation texts, cut to a fixed number of words.
    curve_logits = {}
    picked = np.random.default_rng(0).permutation(np.flatnonzero(truth == 1))[:CURVE_AI_TEXTS]
    sample = np.concatenate([np.flatnonzero(truth == 0), picked])
    for count in LENGTHS:
        keep = [i for i in sample if len(data["validation"][i]["text"].split()) >= count]
        cut = [first_words(data["validation"][i]["text"], count) for i in keep]
        curve_logits[count] = (np.array([combine(w) for w in score(cut)]), truth[keep])

    temperature = fit_temperature(logits["calibration"], labels(data["calibration"]))
    # Strict enough for at most 1% false alarms at every length from 50 words up.
    high = max(
        threshold_at_fpr(x[t == 0], 0.01)
        for x, t in [
            (logits["validation"], truth),
            *(v for k, v in curve_logits.items() if k >= 50),
            (logits["hc3_tuning"], labels(data["hc3_tuning"])),
        ]
    )
    # Never call a text human when its own probability says AI is more likely (logit above 0).
    low = min(0.0, high, float(np.quantile(logits["validation"][truth == 1], MISSED_AI)))
    curve = {
        str(count): {
            "roc_auc": round(float(roc_auc_score(t, x)), 4),
            "human": shares(x[t == 0], low, high),
            "ai": shares(x[t == 1], low, high),
        }
        for count, (x, t) in curve_logits.items()
    }

    reached = [int(count) for count, v in curve.items() if v["roc_auc"] >= MIN_ROC_AUC]
    min_words = min(reached, default=LENGTHS[-1])

    def compute(x, t):
        return all_metrics(x, t, temperature, high)

    report = {
        "combine_windows": {"chosen": chosen, "validation_roc_auc_long_texts": comparison},
        "temperature": round(temperature, 4),
        "limits_as_probability": [round(float(expit(v / temperature)), 4) for v in (low, high)],
        "by_length_validation": curve,
        "min_words": min_words,
        "tests": {
            name: {
                "metrics": with_confidence(compute, x, labels(data[name]), rounds=200),
                "human": shares(x[labels(data[name]) == 0], low, high),
                "ai": shares(x[labels(data[name]) == 1], low, high),
                **shares_by(data[name], x, low, high),
            }
            for name, x in logits.items()
            if name not in ("validation", "calibration", "hc3_tuning")
        },
    }
    write_json(
        folder / "calibration.json",
        {
            "temperature": temperature,
            "logit_threshold": high,
            "authentic_logit_threshold": low,
            "combine": chosen,
            "min_words": min_words,
        },
    )
    cuts = {f"validation_{k}_words": x for k, (x, _) in curve_logits.items()}
    np.savez_compressed(folder / "logits.npz", **logits, **cuts)
    write_json(REPO_ROOT / "experiments" / args.name / "evaluation.json", report)
    for key in ("min_words", "combine_windows", "temperature", "limits_as_probability"):
        print(key, report[key])
    for count, v in curve.items():
        print(count, v["roc_auc"], "human flagged", v["human"]["flagged_ai"], "called real",
              v["human"]["called_authentic"], "| AI flagged", v["ai"]["flagged_ai"], "called real",
              v["ai"]["called_authentic"])  # fmt: skip
    for name, t in report["tests"].items():
        print(name, "auc", t["metrics"]["roc_auc"], "ece", t["metrics"]["ece"]["value"])
        print("   human", t["human"], "\n   ai   ", t["ai"])


if __name__ == "__main__":
    main()
