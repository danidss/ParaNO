"""Pinned downloads. A file is used only if its SHA-256 is the pinned one (for The Well, that of each array it holds),
since a repository can change under the same name."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from huggingface_hub import hf_hub_download


def data_root() -> Path:
    """``PAPER_DATA`` can point at a folder that already holds the files, such as a cluster's shared copy, so nothing
    is downloaded."""
    return Path(os.environ.get("PAPER_DATA", Path.home() / ".cache" / "paper"))


def fetch_pinned(repository: str, revision: str, path: str, sha256: str) -> Path:
    local = local_or_downloaded(repository, revision, path)
    if (digest := file_sha256(local)) != sha256:
        raise ValueError(f"{local} has SHA-256 {digest}, not the pinned {sha256}; delete it to download the pinned "
                         "file.")
    return local


def local_or_downloaded(repository: str, revision: str, path: str) -> Path:
    """Unchecked: each caller checks what it pins."""
    folder = data_root() / repository
    local = folder / path
    if not local.exists():
        hf_hub_download(repository, path, repo_type="dataset", revision=revision, local_dir=folder)
    return local


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
