from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from parano.training.keep import Keep


@dataclass(frozen=True)
class Epoch:
    """``train_loss`` sums each training sample's losses over its optimiser steps and averages over the samples.
    ``seconds`` and ``peak_memory`` (bytes allocated on CUDA, otherwise None) cover the training steps alone, so the
    cost of an epoch does not depend on whether it is validated."""

    epoch: int
    train_loss: float
    valid_error: float | None
    seconds: float
    peak_memory: int | None


@dataclass
class Record:
    """``weights`` holds every kept entry on the CPU; ``fit`` leaves the first entry of ``keep`` loaded in the model."""

    parameters: int
    keep: tuple[Keep, ...]
    kept_epochs: dict[Keep, int]
    history: list[Epoch]
    weights: dict[Keep, dict[str, Tensor]]
