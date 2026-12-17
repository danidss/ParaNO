"""The Littlewood–Paley decomposition of Fig. 2: smooth low-pass filters S_j on dyadic radii (Eq. A3), and the bands
Δ_j between consecutive ones (Eq. A4), which sum to one. Band tensors stack the bands along dim 2, after batch and
channels."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from parano.fourier import wavenumbers

TRANSITION = 9 / 16  # γ: the fraction of its cutoff at which each low-pass filter starts to roll off.


def band_count(grid: Sequence[int]) -> int:
    """J, fixed by the training grid: S_J is the first low-pass filter that passes every mode of the grid. The masks
    stop at S_{J-2}, so the top band also takes the outermost octave."""
    radius = math.sqrt(sum((n // 2) ** 2 for n in grid))
    top = max(math.ceil(math.log2(radius / TRANSITION)) - 1, 0) if radius > 0 else 0
    return max(top - 1, 0) + 2


def low_pass(radius: Tensor, j: int) -> Tensor:
    if j < 0:
        return torch.zeros_like(radius)
    position = radius / (2.0**j * (1 - TRANSITION) + 1e-8) - TRANSITION / (1 - TRANSITION)
    return torch.cos(math.pi / 2 * position.clamp(0.0, 1.0)) ** 2


def band_masks(grid: Sequence[int], count: int, *, device=None, dtype=torch.float32) -> Tensor:
    radius = wavenumbers(grid, device=device, dtype=torch.float64)
    lows = [low_pass(radius, j) for j in range(-1, count - 1)]
    bands = [upper - lower for lower, upper in zip(lows, lows[1:])] + [1 - lows[-1]]
    return torch.stack(bands).to(dtype)


def low_pass_sums(bands: Tensor) -> Tensor:
    """Δ_0 + ... + Δ_{m-2} for m = 2 ... J-1: the low frequencies a paraproduct pairs with band m, two bands below
    it or lower (Eq. 1's i ≤ j - 2)."""
    return torch.cumsum(bands[:, :, :-2], dim=2)


def adjacent_band_sums(bands: Tensor) -> Tensor:
    """Δ_{m-1} + Δ_m + Δ_{m+1} for every band m: the comparable scales of the remainder."""
    zero = torch.zeros_like(bands[:, :, :1])
    return bands + torch.cat([bands[:, :, 1:], zero], dim=2) + torch.cat([zero, bands[:, :, :-1]], dim=2)
