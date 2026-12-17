"""Builds one dataset's file from The Well as published: every trajectory of its train, valid and test splits, one
window of 20 stored frames each, at the stored spacing, projected to the coarse grid.

The window's start is drawn uniformly over all valid starts, seeded by the trajectory's identity alone (dataset, file,
index), so each trajectory contributes one sample of the sliding windows The Well trains on, independent of order and
workers.

    python campaigns/well-2d/build.py --dataset rb --out <root>/data/well2d/rb.h5 [--workers 4] [--limit N]"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import projection
import store
import well


def window_start(source: well.Source, path: str, trajectory: int) -> int:
    return random.Random(f"{source.name}/{path}/{trajectory}").randrange(source.frames - store.WINDOW + 1)


def build_file(task: tuple[str, str, int | None]) -> dict:
    key, path, limit = task
    source = well.SOURCES[key]
    starts, digests, windows = [], [], []
    with well.open_file(source, path) as (file, remote):
        well.check_version(file, source, path)
        parameters = well.parameters(file, source)
        for index in range(well.trajectories(file))[:limit]:
            start = window_start(source, path, index)
            stored = well.read_frames(file, source, index, slice(start, start + store.WINDOW))
            digests.append(hashlib.sha256(stored.tobytes()).hexdigest())
            windows.append(projection.project(torch.from_numpy(stored).double(), source).float().numpy())
            starts.append(start)
    return {"path": path, "trajectories": np.stack(windows), "starts": starts, "index": list(range(len(starts))),
            "parameters": [[parameters[name] for name in source.parameters]] * len(starts), "sha256": digests,
            "remote": {"size": remote.size, "last_modified": remote.last_modified}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=sorted(well.SOURCES))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="the first N files per split and N trajectories per file (a smoke)")
    args = parser.parse_args()
    source = well.SOURCES[args.dataset]
    if args.out.exists():  # written whole or not at all, so an existing file is a finished one
        print(json.dumps({"out": str(args.out), "kept": True}))
        return
    paths = {split: well.files(source, split)[: args.limit] for split in store.SPLITS}
    with Pool(args.workers) as pool:
        records = {split: pool.map(build_file, [(args.dataset, path, args.limit) for path in split_paths])
                   for split, split_paths in paths.items()}
    provenance = {"base": source.base, "revision": source.revision,
                  "files": {r["path"]: r["remote"] for split in records.values() for r in split}}
    writing = args.out.with_name(args.out.name + ".writing")
    store.write(writing, source, records, provenance)
    os.replace(writing, args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    counts = {split: sum(len(r["starts"]) for r in split_records) for split, split_records in records.items()}
    print(json.dumps({"out": str(args.out), "trajectories": counts, "sha256": digest}))


if __name__ == "__main__":
    main()
