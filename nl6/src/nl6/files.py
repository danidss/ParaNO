"""TheNL6's format nl6/2: one HDF5 file per split, so a model is scored after downloading the test split alone, and each
split's samples carry their numbers in the recipe."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor

from . import splits, tasks
from .generators import SEED

FORMAT = "nl6/2"
BOOKKEEPING = ("index", "attempts")


@dataclass(frozen=True)
class SplitFile:
    task: tasks.Task
    split: str
    indices: list[int]
    attempts: Tensor
    arrays: dict[str, Tensor]


def write_split(path: str | Path, task: tasks.Task, split: str, indices: Sequence[int],
                arrays: dict[str, np.ndarray]) -> Path:
    """``arrays`` hold the split's samples in the order of ``indices``, with ``attempts``."""
    if any(len(array) != len(indices) for array in arrays.values()):
        raise ValueError(f"Every array of the {split} split needs one row per index, {len(indices)}.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(format=FORMAT, task=task.name, split=split, seed=SEED, split_seed=splits.SEED,
                            params=json.dumps(dataclasses.asdict(task.params)), constants=json.dumps(task.constants))
        handle.create_dataset("index", data=np.asarray(indices, dtype=np.int64))
        for key, array in arrays.items():
            dtype = np.int32 if key == "attempts" else np.float32
            handle.create_dataset(key, data=np.ascontiguousarray(array, dtype=dtype))
    return path


def read_split(path: str | Path) -> SplitFile:
    with h5py.File(path, "r") as handle:
        refuse_other_formats(handle, path)
        arrays = {key: torch.from_numpy(handle[key][()]) for key in handle if key not in BOOKKEEPING}
        return SplitFile(task_as_made(handle.attrs), str(handle.attrs["split"]), handle["index"][()].tolist(),
                         torch.from_numpy(handle["attempts"][()]), arrays)


def task_as_made(attributes) -> tasks.Task:
    """The checks re-solve each sample with the parameters its file records, which differ from the task's own only in
    files made for tests."""
    task = tasks.task(str(attributes["task"]))
    stored = json.loads(attributes["params"])
    params = dataclasses.replace(task.params, **{key: tuple(value) if isinstance(value, list) else value
                                                 for key, value in stored.items()})
    return dataclasses.replace(task, params=params)


def write_report(path: str | Path, task: tasks.Task, report: dict) -> Path:
    """``report`` is a ``Report.full()``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(format=FORMAT, task=task.name, checks_passed=bool(report.get("passed", False)))
        checks = handle.create_group("checks")
        for key, check in report["checks"].items():
            values = check.get("values")
            node = checks.create_dataset(key, data=np.asarray(values, dtype=np.float64)) if values is not None else checks.create_group(key)
            node.attrs.update({field: json.dumps(value) if isinstance(value, (list, dict)) else value
                               for field, value in check.items() if field != "values" and value is not None})
        nulls = handle.create_group("nulls")
        for key, null in report["nulls"].items():
            group = nulls.create_group(key)
            for field, value in null.items():
                if field == "predictions":
                    group.create_dataset(field, data=np.asarray(value, dtype=np.float32), compression="gzip")
                elif isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.ndim):
                    group.create_dataset(field, data=np.asarray(value, dtype=np.float64))
                elif value is not None:
                    group.attrs[field] = value
        handle.create_group("diagnostics").attrs["json"] = json.dumps(report.get("diagnostics", {}))
    return path


def read_report(path: str | Path) -> dict:
    """Values as stored: check fields that were lists or dicts stay JSON text."""
    with h5py.File(path, "r") as handle:
        refuse_other_formats(handle, path)
        return {"task": str(handle.attrs["task"]), "passed": bool(handle.attrs["checks_passed"]),
                "checks": {key: report_entry(node) for key, node in handle["checks"].items()},
                "nulls": {key: report_entry(node) for key, node in handle["nulls"].items()},
                "diagnostics": json.loads(handle["diagnostics"].attrs["json"])}


def report_entry(node: h5py.Dataset | h5py.Group) -> dict:
    entry = {key: value.item() if isinstance(value, np.generic) else value for key, value in node.attrs.items()}
    if isinstance(node, h5py.Dataset):
        entry["values"] = node[()]
    else:
        entry.update({key: child[()] for key, child in node.items()})
    return entry


def refuse_other_formats(handle: h5py.File, path: str | Path) -> None:
    if handle.attrs.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file.")
