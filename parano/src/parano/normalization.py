from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.utils.data import Dataset


def channel_statistics(x) -> tuple[Tensor, Tensor]:
    """In float64, so a large dataset's sums do not lose the digits its mean and spread are read from."""
    x = torch.as_tensor(x, dtype=torch.float64)
    dims = [0, *range(2, x.ndim)]
    mean = x.mean(dim=dims)
    return mean, (x.pow(2).mean(dim=dims) - mean**2).clamp_min(0).sqrt()


class Normalizer(nn.Module):
    """A ``mean`` and ``std`` per channel, or per point of a grid. A per-point one describes its own grid only, so it
    refuses another."""

    def __init__(self, mean, std) -> None:
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-7))

    @classmethod
    def from_data(cls, x) -> Normalizer:
        return cls(*channel_statistics(x))

    def encode(self, x: Tensor) -> Tensor:
        mean, std = self._broadcast(x)
        return (x - mean) / std

    def decode(self, x: Tensor) -> Tensor:
        mean, std = self._broadcast(x)
        return x * std + mean

    def _broadcast(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self._shaped(self.mean, x), self._shaped(self.std, x)

    @staticmethod
    def _shaped(statistic: Tensor, x: Tensor) -> Tensor:
        if statistic.ndim == 1:
            return statistic.view(1, -1, *([1] * (x.ndim - 2)))
        if statistic.shape[1:] != x.shape[2:]:
            raise ValueError(f"This normaliser holds statistics per point of a {tuple(statistic.shape[1:])} grid, so "
                             f"it cannot normalise a {tuple(x.shape[2:])} grid.")
        return statistic.unsqueeze(0)


class Normalized(nn.Module):
    """Encodes inputs and decodes outputs, so the wrapped model trains in normalised units while losses and errors stay
    in physical ones."""

    def __init__(self, model: nn.Module, input: Normalizer | None = None, output: Normalizer | None = None) -> None:
        super().__init__()
        self.model = model
        self.input = input
        self.output = output

    @classmethod
    def from_training_data(cls, model: nn.Module, train: Dataset) -> Normalized:
        """The output statistics are those of one model call's targets, since the output normaliser decodes each call."""
        targets = train.protocol.targets_per_call(train.targets)
        return cls(model, Normalizer.from_data(train.inputs), Normalizer.from_data(targets))

    def forward(self, x: Tensor, t: Tensor | None = None) -> Tensor:
        """Decodes each call's channels in turn, since a time-query model asked every query stacks their calls."""
        y = self.model(self._encoded(x), t)
        if self.output is None:
            return y
        per_call = y.unflatten(1, (-1, len(self.output.std))).flatten(0, 1)
        return self.output.decode(per_call).view_as(y)

    def calibrate(self, x: Tensor, t: Tensor | None = None) -> None:
        self.model.calibrate(self._encoded(x), t)

    def _encoded(self, x: Tensor) -> Tensor:
        return x if self.input is None else self.input.encode(x)
