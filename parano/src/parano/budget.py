from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


def count_parameters(module: nn.Module) -> int:
    """Real numbers, as the paper counts them: a complex weight counts twice."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in module.parameters())


def widest_width_within(budget: int, build: Callable[[int], nn.Module]) -> int:
    """For a model that grows with its width. Candidates are built on the meta device, so nothing is allocated and no
    random number is drawn."""

    def fits(width: int) -> bool:
        with torch.device("meta"):
            return count_parameters(build(width)) <= budget

    if not fits(1):
        raise ValueError(f"Even width 1 has more than {budget} parameters.")
    low, high = 1, 2
    while fits(high):
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if fits(middle) else (low, middle)
    return low
