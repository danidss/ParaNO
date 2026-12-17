"""Each dataset carries the protocol its samples are trained and scored with. ``training_steps`` yields what one
optimiser step trains on, the inputs of a model call and its targets, so one training loop serves every protocol and
a loop of one's own keeps its loss line in plain view."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor, nn

TrainingStep = tuple[tuple[Tensor, ...], Tensor]


@dataclass(frozen=True)
class Operator:
    def training_steps(self, inputs: Tensor, targets: Tensor) -> Iterator[TrainingStep]:
        yield (inputs,), targets

    def predict(self, model: nn.Module, inputs: Tensor) -> Tensor:
        return model(inputs)

    def targets_per_call(self, targets: Tensor) -> Tensor:
        return targets


@dataclass(frozen=True)
class Rollout:
    """Teacher forcing makes the calls of a rollout independent, so training takes the whole rollout as one optimiser
    step, which can be chunked along the batch to bound memory. The test error scores the autoregressive rollout."""

    input_steps: int
    output_steps: int
    state_channels: int

    def training_steps(self, inputs: Tensor, targets: Tensor) -> Iterator[TrainingStep]:
        window, static = self._window_and_static(inputs)
        windows = []
        for step in range(self.output_steps):
            windows.append(torch.cat([window, static], dim=1))
            window = torch.cat([window[:, self.state_channels :], targets[:, step]], dim=1)
        yield (torch.cat(windows),), torch.cat(list(targets.unbind(dim=1)))

    def predict(self, model: nn.Module, inputs: Tensor) -> Tensor:
        window, static = self._window_and_static(inputs)
        frames = []
        for _ in range(self.output_steps):
            frames.append(model(torch.cat([window, static], dim=1)))
            window = torch.cat([window[:, self.state_channels :], frames[-1]], dim=1)
        return torch.stack(frames, dim=1)

    def targets_per_call(self, targets: Tensor) -> Tensor:
        return targets.flatten(0, 1)

    def _window_and_static(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        frames = self.input_steps * self.state_channels
        return inputs[:, :frames], inputs[:, frames:]


@dataclass(frozen=True)
class TimeQueries:
    """One optimiser step per query, each sample's queries in an order drawn from the global generator, as the paper's
    runs drew them."""

    steps: int
    fields: int

    def training_steps(self, inputs: Tensor, targets: Tensor) -> Iterator[TrainingStep]:
        order = torch.stack([torch.randperm(self.steps) for _ in range(len(inputs))]).to(inputs.device)
        offsets = torch.arange(self.fields, device=inputs.device)
        for query in order.unbind(dim=1):
            channels = (query[:, None] * self.fields + offsets).view(len(inputs), self.fields, *([1] * (targets.ndim - 2)))
            yield (inputs, query), targets.gather(1, channels.expand(-1, -1, *targets.shape[2:]))

    def predict(self, model: nn.Module, inputs: Tensor) -> Tensor:
        """One query per call, so an output normaliser decodes each call's fields."""
        queries = (torch.full((len(inputs),), step, device=inputs.device) for step in range(self.steps))
        return torch.cat([model(inputs, query) for query in queries], dim=1)

    def targets_per_call(self, targets: Tensor) -> Tensor:
        return targets.unflatten(1, (self.steps, self.fields)).flatten(0, 1)


Protocol = Operator | Rollout | TimeQueries
