"""A model's score is the mean over test samples of each one's relative L2 error over every channel, point and predicted frame;
a training run is selected at the epoch with the lowest validation score."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor, nn

from .spectral import octave_errors, relative_l2
from .tasks import Task


def pairs(task: Task, data: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    if task.kind == "operator":
        return data["inputs"], data["targets"]
    frames = data["trajectories"]
    x = frames[:, : task.input_steps].flatten(1, 2)
    if task.static:
        x = torch.cat([x, data["static"]], dim=1)
    return x, frames[:, task.input_steps : task.input_steps + task.output_steps]


def rollout(model, x: Tensor, task: Task) -> Tensor:
    channels = len(task.fields)
    window, static = x[:, : task.input_steps * channels], x[:, task.input_steps * channels :]
    predictions = []
    for _ in range(task.output_steps):
        predictions.append(model(torch.cat([window, static], dim=1)))
        window = torch.cat([window[:, channels:], predictions[-1]], dim=1)
    return torch.stack(predictions, dim=1)


def batched_predictions(model, task: Task, data: dict[str, Tensor], *, batch_size: int,
                        device) -> Iterator[tuple[Tensor, Tensor]]:
    if isinstance(model, nn.Module):
        model.eval()
        if device is None:
            device = next(model.parameters(), torch.empty(0)).device
    device = torch.device(device or "cpu")
    x, y = pairs(task, data)
    for start in range(0, len(x), batch_size):
        inputs, targets = x[start : start + batch_size].to(device), y[start : start + batch_size].to(device)
        yield (rollout(model, inputs, task) if task.kind == "rollout" else model(inputs)), targets


@torch.no_grad()
def relative_errors(model, task: Task, data: dict[str, Tensor], *, batch_size: int = 16, device=None) -> Tensor:
    return torch.cat([relative_l2(prediction.double().flatten(1), targets.double().flatten(1)).cpu()
                      for prediction, targets in batched_predictions(model, task, data, batch_size=batch_size,
                                                                     device=device)])


def score(model, task: Task, data: dict[str, Tensor], *, batch_size: int = 16, device=None) -> float:
    return float(relative_errors(model, task, data, batch_size=batch_size, device=device).mean())


@torch.no_grad()
def evaluate(model, task: Task, data: dict[str, Tensor], *, batch_size: int = 16, device=None,
             keep_predictions: bool = False) -> dict[str, Tensor]:
    """The breakdown of each sample's error that the checks report for their baselines."""
    columns: dict[str, list[Tensor]] = {}
    for prediction, targets in batched_predictions(model, task, data, batch_size=batch_size, device=device):
        rows = {
            "errors": relative_l2(prediction.double().flatten(1), targets.double().flatten(1)),
            "squared_errors": (prediction.double() - targets.double()).flatten(1).pow(2).sum(dim=1),
            "per_channel": torch.stack([relative_l2(prediction.select(-3, c).double().flatten(1), targets.select(-3, c).double().flatten(1))
                                        for c in range(targets.shape[-3])], dim=1),
            "octaves": octave_errors(prediction, targets),
        }
        if task.kind == "rollout":
            rows["per_step"] = torch.stack([relative_l2(prediction[:, s].double().flatten(1), targets[:, s].double().flatten(1))
                                            for s in range(targets.shape[1])], dim=1)
        if keep_predictions:
            rows["predictions"] = prediction.float()
        for key, value in rows.items():
            columns.setdefault(key, []).append(value.cpu())
    return {key: torch.cat(values) for key, values in columns.items()}
