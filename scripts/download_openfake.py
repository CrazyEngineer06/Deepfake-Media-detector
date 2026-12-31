"""Download a fixed sample of OpenFake, one file at a time, verifying each checksum.

Usage: uv run python -m scripts.download_openfake
Interrupted downloads resume when the command is run again. Files that were already turned into
face crops (see data.extract_openfake_faces) are skipped, so their raw copies can be deleted.
"""

import shutil
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_url

from common.config import get_settings
from scripts.download_tiny_genimage import sha256_of

REPO_ID = "ComplexDataLab/OpenFake"
REVISION = "v2.1"
TRAIN_FILES = 8
MIN_FREE_BYTES = 30 * 10**9


def choose_files(names: list[str]) -> list[str]:
    """Training files spread over the whole set, then the test files. Order is download order."""

    def group(prefix: str) -> list[str]:
        return sorted(n for n in names if n.startswith(prefix) and n.endswith(".parquet"))

    train, validation = group("core/train-"), group("core/validation-")
    test, reddit = group("core/test-"), group("reddit/test-")
    chosen = [train[i * len(train) // TRAIN_FILES] for i in range(TRAIN_FILES)]
    return [chosen[0], validation[0], *chosen[1:], test[0], test[len(test) // 2], reddit[0]]


def local_name(name: str) -> str:
    return name.removesuffix(".parquet").replace("/", "_")


def fetch(url: str, target: Path, size: int) -> None:
    """Download over an unreliable connection, always continuing from the bytes already saved.

    huggingface_hub deletes its partial file when it gives up, which would restart a 5 GB file.
    """
    partial = target.with_suffix(".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial.touch()
    if target.exists() and target.stat().st_size == size:
        return
    while (done := partial.stat().st_size) < size:
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})  # noqa: S310
            with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
                if response.status != 206:
                    raise OSError(f"range request answered with {response.status}")
                with partial.open("ab") as file:
                    while block := response.read(1 << 20):
                        file.write(block)
        except (OSError, HTTPException) as error:  # timeouts, resets, failed name lookups
            now = partial.stat().st_size
            print(f"{target.name}: {now / size:.0%}, {type(error).__name__}, retrying", flush=True)
            time.sleep(5 if now > done else 20)
    partial.replace(target)


def main() -> None:
    root = get_settings().data_dir / "openfake"
    info = None
    while info is None:
        try:
            info = HfApi().dataset_info(REPO_ID, revision=REVISION, files_metadata=True)
        except Exception as error:  # the network here drops now and then
            print(f"retrying after {type(error).__name__}", flush=True)
            time.sleep(15)
    files = {f.rfilename: f for f in info.siblings}
    chosen = choose_files(list(files))
    print(f"revision {info.sha}, {sum(files[n].size for n in chosen) / 1e9:.1f} GB", flush=True)

    for number, name in enumerate(chosen, 1):
        ready = root / "ready" / local_name(name)
        inventory = root / "inventory" / f"{local_name(name)}.parquet"
        if ready.exists() or inventory.exists():
            continue
        if shutil.disk_usage(root.parent).free < MIN_FREE_BYTES:
            raise SystemExit("Less than 30 GB of disk space left; stopping")
        start = time.perf_counter()
        path = root / "raw" / name
        fetch(
            hf_hub_url(REPO_ID, name, repo_type="dataset", revision=info.sha),
            path,
            files[name].size,
        )
        if sha256_of(path) != files[name].lfs.sha256:
            raise SystemExit(f"Checksum mismatch: {path}. Delete it and run again.")
        ready.parent.mkdir(parents=True, exist_ok=True)
        ready.touch()  # tells the extractor that the file is complete and verified
        minutes = (time.perf_counter() - start) / 60
        print(f"{number}/{len(chosen)} {name} verified, {minutes:.1f} min", flush=True)
    print("all downloads finished", flush=True)


if __name__ == "__main__":
    main()
