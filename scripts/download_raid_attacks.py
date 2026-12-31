"""Fetch a sample of RAID's reworded AI texts without downloading the whole 11.8 GB file.

Usage: uv run python -m scripts.download_raid_attacks

The file is sorted by domain, model and attack. Small probes first find where the wanted attacks
are, then a few larger pieces are read from there. Only test texts are kept.
"""

import csv
import http.client
import io
import json
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import get_settings
from data.build_raid_manifest import FAMILIES, assign_split, group_key, prepare

URL = "https://dataset.raid-bench.xyz/train.csv"
SIZE = 11_779_491_051
WANTED = {"paraphrase", "synonym"}
PROBES, PROBE_BYTES = 1500, 12_000
PIECES, PIECE_BYTES = 60, 2_500_000  # pieces per attack; at most 300 MB in total
UUID = rb"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
RECORD = re.compile(rb"(?<=\n)" + rb",".join([UUID] * 3) + rb",")
COLUMNS = [
    *("id", "adv_source_id", "source_id", "model", "decoding", "repetition_penalty"),
    *("attack", "domain", "title", "prompt", "generation"),
]


def fetch(start: int, length: int) -> bytes:
    end = min(SIZE, start + length) - 1
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})  # noqa: S310
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
                if response.status == 206:  # 200 would be the start of the whole file
                    return response.read()
        except (OSError, http.client.IncompleteRead):
            pass
        time.sleep(2**attempt)
    raise RuntimeError(f"Could not read bytes {start}-{end}")


def records(piece: bytes) -> list[dict]:
    """The complete rows in a piece cut from the middle of the file."""
    starts = [m.start() for m in RECORD.finditer(piece)]
    if len(starts) < 2:
        return []
    text = piece[starts[0] : starts[-1]].decode("utf-8")
    rows = csv.DictReader(io.StringIO(text, newline=""), fieldnames=COLUMNS)
    return [r for r in rows if None not in r and None not in r.values()]


def main() -> None:
    csv.field_size_limit(2**30)
    root = get_settings().data_dir / "raid"
    offsets = np.linspace(0, SIZE - PROBE_BYTES, PROBES).astype(int).tolist()
    with ThreadPoolExecutor(6) as pool:
        probes = list(pool.map(lambda o: records(fetch(o, PROBE_BYTES)), offsets))
        attacks = [rows[0]["attack"] if rows else None for rows in probes]
        print(Counter(attacks), flush=True)
        rng = np.random.default_rng(0)
        starts = []
        for attack in sorted(WANTED):
            found = [o for o, a in zip(offsets, attacks, strict=True) if a == attack]
            starts += rng.permutation(found)[:PIECES].tolist()
        kept = {}
        for rows in pool.map(lambda o: records(fetch(o, PIECE_BYTES)), starts):
            for row in rows:
                group, family = group_key(row), FAMILIES[row["model"]]
                split = assign_split(group, row["domain"], family)
                if row["attack"] in WANTED and family != "human" and split and "test" in split:
                    kept[row["id"]] = {
                        "id": row["id"],
                        "group": group,
                        "generator": row["model"],
                        "domain": row["domain"],
                        "attack": row["attack"],
                        "label": 1,
                        "split": split,
                        "text": prepare(row["generation"]),
                    }
    rows = [r for r in kept.values() if len(r["text"].split()) >= 20]
    pq.write_table(pa.Table.from_pylist(rows), root / "attacks.parquet")
    print(
        json.dumps(
            {str(k): v for k, v in Counter((r["attack"], r["domain"]) for r in rows).items()}
        )
    )


if __name__ == "__main__":
    main()
