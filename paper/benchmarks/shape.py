from __future__ import annotations

from dataclasses import dataclass

from torch.utils.data import Dataset

from parano.protocols import TimeQueries


@dataclass(frozen=True)
class DataShape:
    """What a model's config takes from its data. ``out_channels`` counts one model call's channels, since a time
    model answers one query per call."""

    in_channels: int
    out_channels: int
    grid: tuple[int, ...]
    time_steps: int | None = None

    @classmethod
    def of(cls, dataset: Dataset) -> DataShape:
        """From the first sample alone, so a large dataset builds no stacked copy of its inputs."""
        inputs, targets = dataset[:1]
        per_call = dataset.protocol.targets_per_call(targets)
        time_steps = dataset.protocol.steps if isinstance(dataset.protocol, TimeQueries) else None
        return cls(int(inputs.shape[1]), int(per_call.shape[1]), tuple(inputs.shape[2:]), time_steps)
