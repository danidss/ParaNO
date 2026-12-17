"""Builds a TheNL6 task folder as published: the three split files from one run of the recipe over samples 0-1399, then
the two check reports."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from . import tasks
from .checks import Samples, run_checks
from .files import read_split, write_report, write_split
from .generators import SEED, generate
from .splits import SPLITS, split_indices


def build(name: str, out: str | Path, *, device=None) -> Path:
    task = tasks.task(name)
    splits = split_indices(task)
    arrays = generate(task, range(task.n_train + task.n_valid + task.n_test), device=device)
    folder = Path(out) / task.name
    for split, indices in splits.items():
        write_split(folder / f"{split}.h5", task, split, indices, {key: value[indices] for key, value in arrays.items()})
    return folder


def read_samples(folder: str | Path) -> tuple[tasks.Task, dict[str, Tensor], dict[str, list[int]]]:
    """Every split's samples in one array per name, each sample at its number."""
    files = {split: read_split(Path(folder) / f"{split}.h5") for split in SPLITS}
    count = 1 + max(max(file.indices) for file in files.values())
    arrays: dict[str, Tensor] = {}
    for file in files.values():
        for key, value in {**file.arrays, "attempts": file.attempts}.items():
            arrays.setdefault(key, torch.zeros((count, *value.shape[1:]), dtype=value.dtype))[file.indices] = value
    return files["train"].task, arrays, {split: file.indices for split, file in files.items()}


def write_reports(folder: str | Path, *, device=None, batch_size: int | None = None) -> dict[str, dict]:
    """Both reports fit their baselines on the training samples. Each holds the samples up to its last one, as the
    published reports did, since the liveness check covers every sample held."""
    task, arrays, splits = read_samples(folder)
    reports = {"train_valid": (splits["train"] + splits["valid"], splits["valid"]),
               "test": (splits["test"], splits["test"])}
    summaries = {}
    for name, (checked, scored) in reports.items():
        held = {key: value[: max(checked) + 1] for key, value in arrays.items()}
        samples = Samples(task, task.params, SEED, held, splits["train"], scored)
        report = run_checks(samples, device=device, batch_size=batch_size, indices=sorted(checked))
        write_report(Path(folder) / "checks" / f"{name}.h5", task, report.full())
        summaries[name] = report.summary()
    return summaries
