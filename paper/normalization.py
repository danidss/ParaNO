"""A cell's normalisers. parano keeps channel statistics only: a per-point mean is the Geo-PDE benchmarks'
convention, and it ties a model to its training grid."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import Dataset

from parano.normalization import Normalized, Normalizer, channel_statistics

KINDS = ("channel", "field")


@dataclass(frozen=True)
class Normalizers:
    """Each side is ``"channel"``, ``"field"`` (a mean per point, so it fixes the grid) or None."""

    input: str | None
    output: str | None

    def __post_init__(self) -> None:
        for kind in (self.input, self.output):
            if kind is not None and kind not in KINDS:
                raise ValueError(f"A normaliser is one of {KINDS} or None; got {kind!r}.")


def field_normalizer(x) -> Normalizer:
    """A mean per point removes the structure every sample shares, such as a mesh, and one std per channel measures
    what remains. A channel no sample changes has nothing left to measure, so it keeps its channel statistics."""
    x = torch.as_tensor(x, dtype=torch.float64)
    field = x.mean(dim=0)
    points = tuple(range(1, field.ndim))
    spread = (x.pow(2).mean(dim=0) - field**2).clamp_min(0).mean(dim=points).sqrt()
    channel_mean, channel_std = channel_statistics(x)
    constant = spread <= 1e-6 * channel_std
    per_channel = (-1, *([1] * len(points)))
    return Normalizer(torch.where(constant.view(per_channel), channel_mean.view(per_channel), field),
                      torch.where(constant, channel_std, spread))


FITTERS = {"channel": Normalizer.from_data, "field": field_normalizer}


def normalized(model: nn.Module, normalizers: Normalizers, train: Dataset) -> nn.Module:
    """The output statistics are those of one model call's targets, since the output normaliser decodes each call."""
    if normalizers.input is None and normalizers.output is None:
        return model
    inputs = FITTERS[normalizers.input](train.inputs) if normalizers.input else None
    outputs = (FITTERS[normalizers.output](train.protocol.targets_per_call(train.targets)) if normalizers.output
               else None)
    return Normalized(model, inputs, outputs)
