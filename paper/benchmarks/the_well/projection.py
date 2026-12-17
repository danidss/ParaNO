"""Band-limited restriction to the coarse grid, never striding, which would fold unresolved modes onto resolved ones.

A periodic axis keeps the frequencies below the coarse grid's Nyquist; the Nyquist mode itself aliases its own conjugate,
so it goes too, as in ``nl6.spectral.truncate``. A wall-bounded axis, whose stored grid includes both walls, is first
reflected evenly: the extension is continuous, so the truncation is the cosine-series projection, without the jump a
periodic truncation would see, and both walls remain grid points."""

from __future__ import annotations

import torch
from torch import Tensor

from paper.benchmarks.the_well.source import Source


def truncate_periodic(x: Tensor, size: int, dim: int) -> Tensor:
    fine = x.shape[dim]
    if not 1 < size <= fine:
        raise ValueError(f"Cannot truncate a periodic axis of {fine} points to {size}.")
    if size == fine:
        return x
    spectrum = torch.fft.fft(x.double().movedim(dim, -1), dim=-1)
    keep = (size + 1) // 2
    coarse = spectrum.new_zeros((*spectrum.shape[:-1], size))
    coarse[..., :keep] = spectrum[..., :keep]
    if keep > 1:
        coarse[..., 1 - keep:] = spectrum[..., 1 - keep:]
    return (torch.fft.ifft(coarse, dim=-1).real * (size / fine)).movedim(-1, dim).to(x.dtype)


def reflect(x: Tensor, dim: int) -> Tensor:
    """The even extension of an axis that includes both of its end points: period 2(N - 1)."""
    x = x.movedim(dim, -1)
    return torch.cat([x, x[..., 1:-1].flip(-1)], dim=-1).movedim(-1, dim)


def truncate_wall(x: Tensor, size: int, dim: int) -> Tensor:
    fine = x.shape[dim]
    if not 2 < size <= fine:
        raise ValueError(f"Cannot truncate a wall-bounded axis of {fine} points to {size}.")
    coarse = truncate_periodic(reflect(x, dim), 2 * (size - 1), dim)
    return coarse.narrow(dim, 0, size)


def project(x: Tensor, source: Source) -> Tensor:
    """(..., X, Y) on the stored grid to (..., X', Y') on ``source.coarse``."""
    for axis, (size, wall) in enumerate(zip(source.coarse, source.walls)):
        dim = x.ndim - 2 + axis
        x = (truncate_wall if wall else truncate_periodic)(x, size, dim)
    return x
