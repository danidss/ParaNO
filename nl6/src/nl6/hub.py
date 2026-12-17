from __future__ import annotations

import hashlib
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

from . import tasks
from .data import FILES, PARTS, REPOSITORY, REVISION


def data_root() -> Path:
    return Path(os.environ.get("NL6_DATA", Path.home() / ".cache" / "nl6"))


def fetch(name: str, part: str) -> Path:
    file = f"{tasks.task(name).name}/{part}.h5"
    if file not in FILES:
        raise ValueError(f"TheNL6 has no {file}; each task has the parts {', '.join(PARTS)}.")
    digest, size = FILES[file]
    path = data_root() / file
    if not path.exists():
        hf_hub_download(REPOSITORY, file, repo_type="dataset", revision=REVISION, local_dir=data_root())
    if path.stat().st_size != size or sha256(path) != digest:
        raise ValueError(f"{path} is not TheNL6's file ({size} bytes, SHA-256 {digest}); delete it to download the "
                         "published one.")
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()
