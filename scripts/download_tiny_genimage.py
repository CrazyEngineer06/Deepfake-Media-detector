"""Download a pinned version of Tiny-GenImage (8.4 GB) and verify its checksums.

Usage: uv run python -m scripts.download_tiny_genimage
Interrupted downloads resume when the command is run again.
"""

import hashlib
import os
from pathlib import Path

# Set before the import below. On a slow connection the Xet downloader held gigabytes in memory
# without saving anything; plain HTTP writes to disk as it goes and can resume.
os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

from common.config import get_settings  # noqa: E402

REPO_ID = "TheKernel01/Tiny-GenImage"
REVISION = "89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69"


def sha256_of(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    target = get_settings().data_dir / "tiny-genimage" / "raw"
    snapshot_download(
        REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        local_dir=target,
        allow_patterns=["data/*.parquet", "README.md"],
        max_workers=4,
    )
    info = HfApi().dataset_info(REPO_ID, revision=REVISION, files_metadata=True)
    shards = [f for f in info.siblings if f.rfilename.endswith(".parquet")]
    for shard in shards:
        if sha256_of(target / shard.rfilename) != shard.lfs.sha256:
            raise SystemExit(f"Checksum mismatch: {shard.rfilename}. Delete it and run again.")
    print(f"{len(shards)} shards verified in {target}")


if __name__ == "__main__":
    main()
