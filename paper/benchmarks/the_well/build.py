"""Builds TheWell-ParaNO's files from The Well as published: every trajectory of a split, one window of 20 stored frames
each, at the stored spacing, projected to the coarse grid, one file per split.

The window's start is drawn uniformly over all valid starts, seeded by the trajectory's identity alone (dataset, file,
index), so each trajectory contributes one sample of the sliding windows The Well trains on, independent of order and
workers."""

from __future__ import annotations

import hashlib
import os
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from paper.benchmarks.the_well import projection, store
from paper.benchmarks.the_well import source as upstream

WORKERS = 4  # each file is read by range requests, so the build waits on the network more than it computes
NUMERIC = ("trajectories", "parameters", "starts", "index")


def window_start(source: upstream.Source, path: str, trajectory: int) -> int:
    return random.Random(f"{source.name}/{path}/{trajectory}").randrange(source.frames - store.WINDOW + 1)


def build_file(job: tuple[str, str]) -> dict:
    """``job`` is a task and one of its upstream files, as one picklable argument for a worker pool."""
    task, path = job
    source = upstream.SOURCES[task]
    starts, digests, windows = [], [], []
    with upstream.open_file(source, path) as file:
        upstream.check_version(file, source, path)
        parameters = upstream.parameters(file, source)
        for index in range(upstream.trajectories(file)):
            start = window_start(source, path, index)
            stored = upstream.read_frames(file, source, index, slice(start, start + store.WINDOW))
            digests.append(hashlib.sha256(stored.tobytes()).hexdigest())
            windows.append(projection.project(torch.from_numpy(stored).double(), source).float().numpy())
            starts.append(start)
    return {"path": path, "trajectories": np.stack(windows), "starts": starts, "index": list(range(len(starts))),
            "parameters": [[parameters[name] for name in source.parameters]] * len(starts), "sha256": digests}


def split_arrays(records: list[dict]) -> dict[str, np.ndarray]:
    """``records`` hold one upstream file each, in the order the split lists them."""
    arrays = {key: np.concatenate([np.asarray(record[key], dtype=store.DTYPES[key]) for record in records])
              for key in NUMERIC}
    arrays["source"] = np.array([record["path"] for record in records for _ in record["starts"]], dtype="S")
    arrays["sha256"] = np.array([digest for record in records for digest in record["sha256"]], dtype="S64")
    return arrays


def build_split(task: str, split: str, out: str | Path, *, workers: int = WORKERS) -> Path:
    """Written whole or not at all, so a file in place is always a finished one."""
    jobs = [(task, path) for path in upstream.files(upstream.SOURCES[task], split)]
    if workers > 1:
        with Pool(workers) as pool:
            records = pool.map(build_file, jobs)
    else:
        records = [build_file(job) for job in jobs]
    path = Path(out) / store.file_path(task, split)
    writing = path.with_name(path.name + ".writing")
    store.write_split(writing, upstream.SOURCES[task], split, split_arrays(records))
    os.replace(writing, path)
    return path


def build(task: str, out: str | Path, *, workers: int = WORKERS) -> list[Path]:
    return [build_split(task, split, out, workers=workers) for split in upstream.SPLITS]
