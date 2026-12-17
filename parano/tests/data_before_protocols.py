"""How ``data.py`` and ``train.py`` loaded, normalised, trained on and predicted samples before datasets carried their
protocols, kept as the reference that the protocols, the normalisers and evaluation preserve. Left out: device
handling and argument checks; ``train_batch`` takes ``rollout_chunk`` in place of the recipe; ``channel_statistics`` is
``Normalizer.fit``'s float64 statistics, whose float32 storage and 1e-7 clamp the tests apply."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset


def relative_l2(pred: Tensor, target: Tensor) -> Tensor:
    dims = tuple(range(1, pred.ndim))
    return torch.linalg.vector_norm(pred - target, dim=dims) / torch.linalg.vector_norm(target, dim=dims)


@dataclass(frozen=True)
class Task:
    kind: str = "operator"
    input_steps: int = 1
    output_steps: int = 1
    state_channels: int = 1

    @classmethod
    def rollout(cls, *, input_steps: int, output_steps: int, state_channels: int) -> Task:
        return cls("rollout", input_steps, output_steps, state_channels)

    @classmethod
    def time_queries(cls, *, steps: int, fields: int) -> Task:
        return cls("time_queries", 1, steps, fields)


class TrajectoryDataset(Dataset):
    def __init__(self, trajectories, *, input_steps: int, output_steps: int, static=None) -> None:
        self.trajectories = torch.as_tensor(trajectories, dtype=torch.float32)
        self.static = None if static is None else torch.as_tensor(static, dtype=torch.float32)
        self.input_steps, self.output_steps = int(input_steps), int(output_steps)

    @property
    def targets(self) -> Tensor:
        frames = self.trajectories[:, self.input_steps : self.input_steps + self.output_steps]
        return frames.reshape(-1, *frames.shape[2:])

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        frames = self.trajectories[index, : self.input_steps]
        x = frames.reshape(-1, *frames.shape[2:])
        if self.static is not None:
            x = torch.cat([x, self.static[index]])
        return x, self.trajectories[index, self.input_steps : self.input_steps + self.output_steps]


def channel_statistics(x) -> tuple[Tensor, Tensor]:
    """``Normalizer.fit(x)``'s statistics, which it stored in float32 with the std clamped at 1e-7."""
    x = torch.as_tensor(x, dtype=torch.float64)
    dims = [0, *range(2, x.ndim)]
    mean = x.mean(dim=dims)
    return mean, (x.pow(2).mean(dim=dims) - mean**2).clamp_min(0).sqrt()


def teacher_forced_windows(x: Tensor, y: Tensor, task: Task) -> tuple[Tensor, Tensor]:
    frames = task.input_steps * task.state_channels
    window, static = x[:, :frames], x[:, frames:]
    windows = []
    for step in range(task.output_steps):
        windows.append(torch.cat([window, static], dim=1))
        window = torch.cat([window[:, task.state_channels :], y[:, step]], dim=1)
    return torch.cat(windows), torch.cat(list(y.unbind(dim=1)))


def rollout(model: nn.Module, x: Tensor, task: Task) -> Tensor:
    frames = task.input_steps * task.state_channels
    window, static = x[:, :frames], x[:, frames:]
    predictions = []
    for _ in range(task.output_steps):
        predictions.append(model(torch.cat([window, static], dim=1)))
        window = torch.cat([window[:, task.state_channels :], predictions[-1]], dim=1)
    return torch.stack(predictions, dim=1)


@torch.no_grad()
def predict(model: nn.Module, dataset: Dataset, task: Task = Task(), *, batch_size: int = 16) -> Tensor:
    model.eval()
    outputs = []
    for x, _ in DataLoader(dataset, batch_size=batch_size):
        outputs.append((rollout(model, x, task) if task.kind == "rollout" else model(x)).cpu())
    return torch.cat(outputs)


def _backward(prediction: Tensor, target: Tensor) -> Tensor:
    loss = relative_l2(prediction, target).sum()
    loss.backward()
    return loss.detach().double()


def train_batch(model, optimizer, x: Tensor, y: Tensor, task: Task, rollout_chunk: int | None) -> float:
    if task.kind == "time_queries":
        return _train_queries(model, optimizer, x, y, task)
    optimizer.zero_grad(set_to_none=True)
    if task.kind == "operator":
        total = _backward(model(x), y)
    else:
        windows, targets = teacher_forced_windows(x, y, task)
        size = rollout_chunk or len(windows)
        total = sum(_backward(model(part), target) for part, target in zip(windows.split(size), targets.split(size)))
    optimizer.step()
    return float(total)


def _train_queries(model, optimizer, x: Tensor, y: Tensor, task: Task) -> float:
    fields = task.state_channels
    order = torch.stack([torch.randperm(task.output_steps) for _ in range(len(x))]).to(x.device)
    offsets = torch.arange(fields, device=x.device)
    total = 0.0
    for query in order.unbind(dim=1):
        channels = (query[:, None] * fields + offsets).view(len(x), fields, *([1] * (y.ndim - 2)))
        optimizer.zero_grad(set_to_none=True)
        total += _backward(model(x, query), y.gather(1, channels.expand(-1, -1, *y.shape[2:])))
        optimizer.step()
    return float(total)
