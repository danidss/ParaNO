from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from torch import Tensor

from .. import protocol
from ..tasks import Task


@dataclass
class Samples:
    task: Task
    params: object
    seed: int
    arrays: dict[str, Tensor]
    train: list[int]
    test: list[int]

    @property
    def count(self) -> int:
        return len(next(iter(self.arrays.values())))

    @property
    def attempts(self) -> Tensor:
        return self.arrays.get("attempts", torch.ones(self.count, dtype=torch.int32))

    def split(self, indices: list[int]) -> dict[str, Tensor]:
        return {key: value[indices] for key, value in self.arrays.items() if key != "attempts"}



class Report:
    def __init__(self, samples: Samples, indices: list[int]) -> None:
        self.samples, self.indices, self.checks, self.nulls, self.diagnostics = samples, indices, {}, {}, {}
        self.columns: dict[str, Tensor] = {}

    def put(self, key: str, indices: list[int], values: Tensor) -> None:
        column = self.columns.setdefault(key, torch.full((self.samples.count,), math.nan, dtype=torch.float64))
        column[indices] = values.detach().double().cpu().reshape(len(indices))

    def column(self, key: str, indices: list[int] | None = None) -> Tensor:
        values = self.columns[key]
        return values if indices is None else values[indices]

    def check(self, key: str, description: str, *, values: Tensor | None = None, value: float | None = None,
              statistic: str = "max", threshold: float | None = None, relation: str = "<=", indices: list[int] | None = None) -> dict:
        entry = {"description": description, "statistic": statistic, "threshold": threshold, "relation": relation}
        if values is None and key in self.columns:
            values = self.column(key, self.indices if indices is None else indices)
        if values is not None:
            values = values.detach().double().cpu().flatten()
            entry.update(p50=_quantile(values, 0.5), p99=_quantile(values, 0.99), max=_extreme(values, max),
                         min=_extreme(values, min), nonfinite=int((~torch.isfinite(values)).sum()))
            entry["values"] = values.numpy()
            if value is None:
                value = {"max": entry["max"], "min": entry["min"], "median": entry["p50"]}[statistic]
        entry["value"] = float(value)
        if threshold is not None:
            entry["passed"] = bool(entry["value"] <= threshold if relation == "<=" else entry["value"] >= threshold)
            if values is not None and entry["nonfinite"]:
                entry["passed"] = False
        else:
            entry["passed"] = None
        self.checks[key] = entry
        return entry

    def null(self, key: str, model=None, *, data: dict[str, Tensor] | None = None, chunks: list | None = None, keep: bool = False,
             batch_size: int = 32, device=None, **extra) -> dict:
        """``chunks`` serves models tied to the samples they predict, such as per-sample solvers."""
        start = time.perf_counter()
        if chunks is None:
            data = self.samples.split(self.samples.test) if data is None else data
            result = protocol.evaluate(model, self.samples.task, data, batch_size=batch_size, device=device, keep_predictions=keep)
        else:
            pieces = [protocol.evaluate(part_model, self.samples.task, part, batch_size=len(next(iter(part.values()))), device=device,
                                        keep_predictions=keep) for part_model, part in chunks]
            result = {name: torch.cat([piece[name] for piece in pieces]) for name in pieces[0]}
        seconds = time.perf_counter() - start
        errors = result["errors"]
        entry = {"score": float(errors.mean()), "median": float(errors.median()), "p99": _quantile(errors, 0.99),
                 "diverged": int((~torch.isfinite(errors)).sum()),
                 "errors": errors.numpy(), "per_channel": result["per_channel"].mean(dim=0).tolist(),
                 "octaves": torch.nanmean(result["octaves"], dim=0).tolist(), "seconds": seconds,
                 "seconds_per_sample": seconds / len(errors), **extra}
        if "per_step" in result:
            entry["per_step"] = result["per_step"].mean(dim=0).tolist()
        if keep:
            entry["predictions"] = result["predictions"].numpy()
        self.nulls[key] = entry
        return entry

    def summary(self) -> dict:
        def strip(entry: dict) -> dict:
            return {key: value for key, value in entry.items() if key not in ("values", "errors", "predictions")}

        gated = [entry["passed"] for entry in self.checks.values() if entry["passed"] is not None]
        return {"task": self.samples.task.name, "samples": len(self.indices), "passed": bool(gated) and all(gated),
                "failed": [key for key, entry in self.checks.items() if entry["passed"] is False],
                "checks": {key: strip(entry) for key, entry in self.checks.items()},
                "nulls": {key: strip(entry) for key, entry in self.nulls.items()}, "diagnostics": self.diagnostics}

    def full(self) -> dict:
        summary = self.summary()
        summary["checks"], summary["nulls"] = self.checks, self.nulls
        return summary


def _quantile(values: Tensor, q: float) -> float:
    finite = values[torch.isfinite(values)].double()
    return float(torch.quantile(finite, q)) if len(finite) else math.nan


def _extreme(values: Tensor, pick) -> float:
    if not bool(torch.isfinite(values).all()):
        return math.nan
    return float(pick(values.tolist()))


def batches(indices: list[int], size: int):
    for start in range(0, len(indices), size):
        yield indices[start : start + size]


def band_cutoff(store: int) -> int:
    return 2 * (store // 2) // 3


class Zero:
    def __init__(self, task: Task) -> None:
        self.channels = len(task.targets)

    def __call__(self, x: Tensor) -> Tensor:
        return x.new_zeros((len(x), self.channels, *x.shape[-2:]))
