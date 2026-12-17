"""The campaign's dataset files: The Well's train, valid and test splits, one window per trajectory, projected to the coarse
grid. Each trajectory keeps its provenance: source file, index, physical parameters, window start, and the SHA-256 of
the stored float32 frames it was projected from."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch

from well import Source

FORMAT = "well2d/2"
SPLITS = ("train", "valid", "test")
WINDOW = 20
INPUT_STEPS = 10
COLUMNS = {"trajectories": np.float32, "parameters": np.float64, "starts": np.int32, "index": np.int32}


def write(path: Path, source: Source, splits: dict[str, list[dict]], provenance: dict) -> None:
    """``splits`` maps each split to records, one per source file, in a fixed order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.attrs.update(format=FORMAT, dataset=source.name, fields=json.dumps(source.fields),
                          walls=json.dumps(source.walls), grid=json.dumps(source.coarse), window=WINDOW,
                          input_steps=INPUT_STEPS, provenance=json.dumps(provenance))
        for split, records in splits.items():
            group = file.create_group(split)
            for key, dtype in COLUMNS.items():
                group.create_dataset(key, data=np.concatenate([np.asarray(r[key], dtype=dtype) for r in records]))
            group.create_dataset("source", data=np.array([r["path"] for r in records for _ in r["starts"]], dtype="S"))
            group.create_dataset("sha256", data=np.array([d for r in records for d in r["sha256"]], dtype="S64"))


def read(path: Path) -> tuple[dict, dict[str, dict[str, torch.Tensor]]]:
    with h5py.File(path, "r") as file:
        if file.attrs.get("format") != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} file.")
        attributes = {key: file.attrs[key] for key in file.attrs}
        splits = {split: {key: torch.from_numpy(file[split][key][()]) for key in COLUMNS} for split in SPLITS}
    return attributes, splits
