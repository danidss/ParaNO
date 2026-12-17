"""The Well's Rayleigh-Benard and shear flow of Tab. 2, read from TheWell-ParaNO: The Well's own splits, one 20-frame
window per trajectory, projected to the paper's grids. ``build_from_upstream`` makes the same files from The Well's
own, so the re-host need not be trusted."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from parano import TrajectoryDataset
from paper.benchmarks.download import data_root
from paper.benchmarks.shape import DataShape
from paper.benchmarks.the_well import build, store
from paper.benchmarks.the_well.source import SOURCES, SPLITS

TITLE = "The Well"
REPOSITORY = store.REPOSITORY
REVISION = store.REVISION
LICENSE = "CC-BY-4.0"
SIZES = {"rayleigh_benard": {"train": 1400, "valid": 175, "test": 175},
         "shear_flow": {"train": 896, "valid": 112, "test": 112}}
TASKS = tuple(SIZES)


def shape(task: str) -> DataShape:
    channels = len(SOURCES[task].fields)
    return DataShape(store.INPUT_STEPS * channels, channels, SOURCES[task].coarse)


def sizes(task: str) -> dict[str, int]:
    return dict(SIZES[task])


def load(task: str, split: str) -> Dataset:
    trajectories = torch.from_numpy(store.read(store.fetch(task, split))["trajectories"])
    return TrajectoryDataset(trajectories, input_steps=store.INPUT_STEPS, output_steps=store.WINDOW - store.INPUT_STEPS)


def files(task: str, split: str) -> tuple[str, ...]:
    return (store.file_path(task, split),)


def local_folder() -> Path:
    return data_root() / REPOSITORY


def download() -> list[Path]:
    return [store.fetch(task, split) for task in TASKS for split in SPLITS]


def build_from_upstream(*, workers: int = build.WORKERS) -> list[Path]:
    """Into the folder downloads go, so the built files are read, and checked against the pins, as downloaded ones."""
    for task in TASKS:
        build.build(task, data_root() / REPOSITORY, workers=workers)
    return download()
