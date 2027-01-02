"""Download the chosen VIBECHECK clips (7.5 GB) and check each against its published SHA-256.

Usage: uv run hf auth login   (once, after accepting the license on the dataset page)
       uv run python -m data.download_vibecheck

Running it again continues with what is missing.
"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download

from common.config import get_settings
from data.choose_vibecheck import choose

REPO = "nask-deepfakes/VIBECHECK"
REVISION = "2f8eabe7002d6ef82d06375959d0b4c0750b0155"


def main() -> None:
    root = get_settings().data_dir / "vibecheck"
    listing = json.loads((root / "files.json").read_text(encoding="utf-8"))["siblings"]
    wanted = {f["rfilename"]: f["lfs"]["sha256"] for f in listing if "lfs" in f}
    names = [row["file"] for row in choose(root)]

    def fetch(name: str) -> str:
        path = root / name
        if not path.exists():
            path = Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION,
                                        local_dir=root))  # fmt: skip
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != wanted[name]:
                raise SystemExit(f"{name} is damaged. Delete it and run again.")
        return name

    with ThreadPoolExecutor(4) as pool:
        for done, name in enumerate(pool.map(fetch, names), 1):
            if done % 20 == 0 or done == len(names):
                print(done, "of", len(names), name, flush=True)


if __name__ == "__main__":
    main()
