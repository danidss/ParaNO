"""What a run reads from the hub, sized before anything is fetched. A file already on disk is sized there; the rest by
the hub's listing at the pinned revisions, since a pin fixes what a file holds but not, for The Well, its bytes. The
line only informs, so a listing the hub cannot give, offline or otherwise, leaves those sizes unknown and stops
nothing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, try_to_load_from_cache
from huggingface_hub.errors import HTTPError

from parano import pretrained
from paper import benchmarks


@dataclass(frozen=True)
class Repository:
    """``folder`` keeps a dataset's files once downloaded; weights live in the hub's own cache."""

    name: str
    revision: str
    kind: str
    folder: Path | None = None


Files = dict[Repository, list[str]]


def needed(cells: Iterable, seeds: Sequence[int], *, model_files: Sequence[str], data: bool) -> Files:
    """``model_files`` are read for every seed of every cell; ``data`` adds each cell's test split."""
    files: Files = {}
    model = Repository(pretrained.REPOSITORY, pretrained.REVISION, "model")
    for cell in cells:
        if model_files:
            files.setdefault(model, []).extend(f"{cell.id}/s{seed}/{name}" for seed in seeds for name in model_files)
        if data:
            module = benchmarks.benchmark(cell.benchmark)
            repository = Repository(module.REPOSITORY, module.REVISION, "dataset",
                                    benchmarks.local_folder(cell.benchmark))
            paths = files.setdefault(repository, [])
            paths.extend(path for path in benchmarks.files(cell.benchmark, cell.task, "test") if path not in paths)
    return files


def local_copy(repository: Repository, path: str) -> Path | None:
    if repository.folder is not None:
        local = repository.folder / path
        return local if local.exists() else None
    cached = try_to_load_from_cache(repository.name, path, revision=repository.revision, repo_type=repository.kind)
    return Path(cached) if isinstance(cached, str) else None


def hosted_bytes(repository: Repository, paths: Sequence[str]) -> int | None:
    """None where the hub cannot list them: offline, unreachable, or a repository the token cannot see."""
    try:
        listing = HfApi().get_paths_info(repository.name, list(paths), revision=repository.revision,
                                         repo_type=repository.kind)
    except (OSError, HTTPError):
        return None
    return sum(entry.size for entry in listing)


def describe_repository(repository: Repository, paths: Sequence[str]) -> str:
    copies = {path: local_copy(repository, path) for path in paths}
    on_disk = [copy for copy in copies.values() if copy is not None]
    missing = [path for path, copy in copies.items() if copy is None]
    parts = [f"{len(on_disk)} on disk ({readable(sum(copy.stat().st_size for copy in on_disk))})"] if on_disk else []
    if missing:
        parts.append(f"{len(missing)} to fetch ({fetch_size(repository, missing)})")
    return f"{repository.name}: {', '.join(parts)}"


def fetch_size(repository: Repository, paths: Sequence[str]) -> str:
    size = hosted_bytes(repository, paths)
    return "size unknown: the hub cannot list them" if size is None else readable(size)


def describe(files: Files) -> str:
    if not files:
        return "Downloads: none."
    return f"Files at the pinned revisions: {'; '.join(describe_repository(*entry) for entry in files.items())}."


def readable(size: int) -> str:
    return f"{size / 1e9:.2f} GB" if size >= 1e9 else f"{size / 1e6:.1f} MB"
