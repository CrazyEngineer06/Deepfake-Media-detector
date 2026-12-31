"""Clean RAID's unaltered texts, choose a balanced subset and assign grouped splits.

Usage: uv run python -m data.build_raid_manifest

A human text and every AI text written from the same title stay in one split. Two complete model
families and one domain never appear in training, validation or calibration.
"""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from common.config import REPO_ROOT, get_settings
from detectors.text.cleaning import GIVEAWAY, clean, strip_opening

FAMILIES = {
    "human": "human",
    "chatgpt": "openai",
    "gpt2": "openai",
    "gpt3": "openai",
    "gpt4": "openai",
    "llama-chat": "llama",
    "mpt": "mpt",
    "mpt-chat": "mpt",
    "cohere": "cohere",
    "cohere-chat": "cohere",
    "mistral": "mistral",
    "mistral-chat": "mistral",
}
HELD_OUT_FAMILIES = {"cohere", "mistral"}
HELD_OUT_DOMAIN = "reviews"
MIN_WORDS = 20


def number(*parts: str) -> int:
    """A fixed pseudo-random number for these strings, independent of the order of the file."""
    return int.from_bytes(hashlib.sha256("\0".join(parts).encode()).digest()[:8], "big")


def group_split(group: str) -> str:
    share = number("split", group) % 100
    if share < 70:
        return "train"
    if share < 80:
        return "validation"
    return "calibration" if share < 85 else "test"


def assign_split(group: str, domain: str, family: str) -> str | None:
    """The split for a text, or None when it must not be used."""
    split = group_split(group)
    if domain == HELD_OUT_DOMAIN:
        # Unfamiliar models on an unfamiliar topic would mix two effects.
        return None if family in HELD_OUT_FAMILIES else "test_unseen_domain"
    if family in HELD_OUT_FAMILIES:
        return "test_unseen_llm" if split == "test" else None
    return "test_seen" if split == "test" else split


def group_key(row: dict) -> str:
    title = clean(row["title"]).lower()
    return f"{row['domain']}|{title or row['source_id']}"


def read_rows(path: Path):
    csv.field_size_limit(2**30)
    with path.open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def prepare(text: str) -> str:
    return clean(strip_opening(text))


def main() -> None:
    root = get_settings().data_dir / "raid"
    dropped, chosen = Counter(), {}
    for row in read_rows(root / "raw" / "train_none.csv"):
        generator, domain = row["model"], row["domain"]
        group = group_key(row)
        split = assign_split(group, domain, FAMILIES[generator])
        if split is None:
            dropped["held out, outside the test groups"] += 1
            continue
        if generator != "human" and GIVEAWAY.search(row["generation"]):
            dropped["AI names itself or refuses"] += 1
            continue
        # One text per title and generator: RAID has up to four settings for each.
        key, rank = (group, generator), number("variant", row["id"])
        if key in chosen and chosen[key][0] <= rank:
            dropped["other settings"] += 1
            continue
        dropped["other settings"] += key in chosen
        chosen[key] = (rank, row, split)

    seen, rows = set(), []
    for (group, generator), (_, row, split) in sorted(chosen.items(), key=lambda item: item[0]):
        text = prepare(row["generation"])
        digest = hashlib.sha256(text.lower().encode()).hexdigest()
        if len(text.split()) < MIN_WORDS:
            dropped["too short"] += 1
        elif digest in seen:
            dropped["duplicate text"] += 1
        else:
            seen.add(digest)
            rows.append(
                {
                    "id": row["id"],
                    "source_id": row["source_id"],
                    "group": group,
                    "generator": generator,
                    "family": FAMILIES[generator],
                    "domain": row["domain"],
                    "label": int(generator != "human"),
                    "split": split,
                    "words": len(text.split()),
                    "sha256": digest,
                    "text": text,
                }
            )
    pq.write_table(pa.Table.from_pylist(rows), root / "manifest.parquet")

    counts: dict = defaultdict(Counter)
    for r in rows:
        counts[r["split"]][r["generator"]] += 1
    digest = hashlib.sha256("".join(r["sha256"] for r in rows).encode()).hexdigest()
    summary = {
        "texts": len(rows),
        "texts_sha256": digest,
        "held_out_families": sorted(HELD_OUT_FAMILIES),
        "held_out_domain": HELD_OUT_DOMAIN,
        "dropped": dict(dropped),
        "splits": {s: dict(sorted(c.items())) for s, c in sorted(counts.items())},
        "domains": dict(Counter(r["domain"] for r in rows if r["label"] == 0)),
    }
    out = REPO_ROOT / "experiments" / "raid" / "manifest_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
