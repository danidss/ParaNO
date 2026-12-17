from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from . import protocol, tasks
from .files import SplitFile, read_split
from .hub import fetch
from .splits import SPLITS


@dataclass(frozen=True)
class Benchmark:
    """Each method downloads only the split it reads, so scoring a model fetches the test split alone."""

    task: tasks.Task

    def arrays(self, split: str = "train") -> dict[str, Tensor]:
        return self.read(split).arrays

    def indices(self, split: str = "train") -> list[int]:
        return self.read(split).indices

    def pairs(self, split: str = "train") -> tuple[Tensor, Tensor]:
        return protocol.pairs(self.task, self.arrays(split))

    def relative_errors(self, model, split: str = "test", *, batch_size: int = 16, device=None) -> Tensor:
        return protocol.relative_errors(model, self.task, self.arrays(split), batch_size=batch_size, device=device)

    def score(self, model, split: str = "test", *, batch_size: int = 16, device=None) -> float:
        return float(self.relative_errors(model, split, batch_size=batch_size, device=device).mean())

    def read(self, split: str) -> SplitFile:
        if split not in SPLITS:
            raise ValueError(f"TheNL6 has no {split!r} split; choose from {', '.join(SPLITS)}.")
        return read_split(fetch(self.task.name, split))


def load(name: str) -> Benchmark:
    return Benchmark(tasks.task(name))
