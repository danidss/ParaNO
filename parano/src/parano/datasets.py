"""Datasets index by a sample or by a slice of samples, so evaluation takes its batches in order without a sampler,
and hence without drawing a random number."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import Dataset

from parano.protocols import Operator, Rollout, TimeQueries


def _as_float32(values) -> Tensor:
    return torch.as_tensor(values, dtype=torch.float32)


class OperatorDataset(Dataset):
    def __init__(self, inputs, targets) -> None:
        self.inputs, self.targets = _as_float32(inputs), _as_float32(targets)
        shapes = f"inputs {tuple(self.inputs.shape)} and targets {tuple(self.targets.shape)}"
        if min(self.inputs.ndim, self.targets.ndim) < 3:
            raise ValueError(f"Expected (N, C, *grid) for both {shapes}.")
        if len(self.inputs) != len(self.targets):
            raise ValueError(f"The {shapes} hold different sample counts.")
        self.protocol = Operator()

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int | slice) -> tuple[Tensor, Tensor]:
        return self.inputs[index], self.targets[index]


class TimeQueryDataset(OperatorDataset):
    """``targets`` stack the queries along channels, each query's fields together, since that is how the model's
    answer to every query stacks them."""

    def __init__(self, inputs, targets, *, steps: int) -> None:
        super().__init__(inputs, targets)
        if self.targets.shape[1] % steps:
            raise ValueError(f"{self.targets.shape[1]} target channels do not split into {steps} queries.")
        self.protocol = TimeQueries(steps=steps, fields=self.targets.shape[1] // steps)


class TrajectoryDataset(Dataset):
    """A trajectory longer than one window is refused rather than cut, since which windows to take from it is the
    data's choice."""

    def __init__(self, trajectories, *, input_steps: int, output_steps: int, static=None) -> None:
        self.trajectories = _as_float32(trajectories)
        self.static = None if static is None else _as_float32(static)
        frames = int(input_steps) + int(output_steps)
        if self.trajectories.ndim < 4:
            raise ValueError(f"Expected (N, T, C, *grid) for trajectories {tuple(self.trajectories.shape)}.")
        if self.trajectories.shape[1] < frames:
            raise ValueError(f"Trajectories {tuple(self.trajectories.shape)} are too short for {frames} frames.")
        if self.trajectories.shape[1] > frames:
            raise ValueError(f"Trajectories of {self.trajectories.shape[1]} frames are longer than one window of "
                             f"{input_steps} + {output_steps}; cut them into windows of {frames} frames first.")
        if self.static is not None and len(self.static) != len(self.trajectories):
            raise ValueError("static needs one entry per trajectory.")
        self.protocol = Rollout(int(input_steps), int(output_steps), state_channels=int(self.trajectories.shape[2]))

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, index: int | slice) -> tuple[Tensor, Tensor]:
        channels_axis = 2 - self.trajectories.ndim
        frames = self.trajectories[index, : self.protocol.input_steps]
        inputs = frames.flatten(channels_axis - 1, channels_axis)
        if self.static is not None:
            inputs = torch.cat([inputs, self.static[index]], dim=channels_axis)
        return inputs.contiguous(), self.trajectories[index, self.protocol.input_steps :].contiguous()

    @property
    def inputs(self) -> Tensor:
        return self[:][0]

    @property
    def targets(self) -> Tensor:
        return self[:][1]
