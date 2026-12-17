"""TheNL6 of Tab. 3 as parano datasets, read through nl6, which pins and checks its own files."""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset

import nl6
from nl6 import data, hub, splits
from parano import OperatorDataset, TrajectoryDataset
from paper.benchmarks.shape import DataShape

TITLE = "TheNL6"
REPOSITORY = data.REPOSITORY
REVISION = data.REVISION
LICENSE = "CC-BY-4.0"
SPLITS = splits.SPLITS
TASKS = tuple(nl6.TASKS)


def shape(task: str) -> DataShape:
    spec = nl6.task(task)
    return DataShape(spec.in_channels, spec.out_channels, spec.grid)


def sizes(task: str) -> dict[str, int]:
    spec = nl6.task(task)
    return {"train": spec.n_train, "valid": spec.n_valid, "test": spec.n_test}


def load(task: str, split: str) -> Dataset:
    spec, arrays = nl6.task(task), nl6.load(task).arrays(split)
    if spec.kind == "operator":
        return OperatorDataset(arrays["inputs"], arrays["targets"])
    return TrajectoryDataset(arrays["trajectories"], input_steps=spec.input_steps, output_steps=spec.output_steps,
                             static=arrays.get("static"))


def files(task: str, split: str) -> tuple[str, ...]:
    return (f"{task}/{split}.h5",)


def local_folder() -> Path:
    return hub.data_root()


def download() -> list[Path]:
    return [nl6.fetch(task, split) for task in TASKS for split in SPLITS]
