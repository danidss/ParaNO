"""The paper's benchmarks as parano datasets. Each module states its tasks, their shapes and split sizes, its
repository and licence, and reads one split at a time, so scoring a model reads its test split alone where the files
allow it."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

from torch.utils.data import Dataset

from paper.benchmarks import geo_pde, nl6, the_well
from paper.benchmarks.shape import DataShape

BENCHMARKS: dict[str, ModuleType] = {"geo_pde": geo_pde, "the_well": the_well, "nl6": nl6}


def benchmark(name: str) -> ModuleType:
    if name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark {name!r}; choose from {', '.join(BENCHMARKS)}.")
    return BENCHMARKS[name]


def task_of(name: str, task: str) -> ModuleType:
    module = benchmark(name)
    if task not in module.TASKS:
        raise ValueError(f"{name} has no task {task!r}; choose from {', '.join(module.TASKS)}.")
    return module


def load(name: str, task: str, split: str) -> Dataset:
    module = task_of(name, task)
    if split not in module.SPLITS:
        raise ValueError(f"{name} has no {split!r} split; choose from {', '.join(module.SPLITS)}.")
    return module.load(task, split)


def shape(name: str, task: str) -> DataShape:
    return task_of(name, task).shape(task)


def sizes(name: str, task: str) -> dict[str, int]:
    return task_of(name, task).sizes(task)


def files(name: str, task: str, split: str) -> tuple[str, ...]:
    """The paths in the benchmark's repository that the split is read from."""
    return task_of(name, task).files(task, split)


def local_folder(name: str) -> Path:
    """Where the benchmark's files are kept once downloaded, so a file already there is not fetched again."""
    return benchmark(name).local_folder()


def has_valid_split(name: str) -> bool:
    return "valid" in benchmark(name).SPLITS


def download_benchmark(name: str) -> list[Path]:
    return benchmark(name).download()


def check_built_from_upstream(name: str) -> None:
    """Only The Well's files are made by this repository; the others are downloaded as their authors published them."""
    if not hasattr(benchmark(name), "build_from_upstream"):
        raise ValueError(f"{name} is downloaded as published; only the_well is built from upstream.")


def build_benchmark(name: str) -> list[Path]:
    check_built_from_upstream(name)
    return benchmark(name).build_from_upstream()
