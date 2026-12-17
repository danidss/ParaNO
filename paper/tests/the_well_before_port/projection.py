"""Band-limited restriction to the coarse grid, never striding, which would fold unresolved modes onto resolved ones.

A periodic axis keeps the frequencies below the coarse grid's Nyquist; the Nyquist mode itself aliases its own conjugate,
so it goes too, as in ``nl6.spectral.truncate``. A wall-bounded axis, whose stored grid includes both walls, is first
reflected evenly: the extension is continuous, so the truncation is the cosine-series projection, without the jump a
periodic truncation would see, and both walls remain grid points."""

from __future__ import annotations

import torch
from torch import Tensor

from well import Source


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


def _periodic_power(x: Tensor, walls: tuple[bool, bool]) -> Tensor:
    for axis, wall in enumerate(walls):
        if wall:
            x = reflect(x, x.ndim - 2 + axis)
    return torch.fft.fft2(x.double()).abs().square()


def _frequencies(shape: tuple[int, int]) -> tuple[Tensor, Tensor]:
    kx = torch.fft.fftfreq(shape[0], d=1.0 / shape[0]).double().view(-1, 1)
    ky = torch.fft.fftfreq(shape[1], d=1.0 / shape[1]).double().view(1, -1)
    return kx, ky


def lost_fraction(x: Tensor, source: Source) -> Tensor:
    """Per leading index, the share of the stored field's energy that the projection removes."""
    power = _periodic_power(x, source.walls)
    kx, ky = _frequencies(power.shape[-2:])
    periods = [2 * (size - 1) if wall else size for size, wall in zip(source.coarse, source.walls)]
    kept = (kx.abs() < periods[0] / 2) & (ky.abs() < periods[1] / 2)
    return 1.0 - (power * kept).sum(dim=(-2, -1)) / power.sum(dim=(-2, -1)).clamp_min(1e-300)


def headroom(x: Tensor, walls: tuple[bool, bool]) -> Tensor:
    """Per leading index, the share of energy above 2/3 of the grid's Nyquist, in frequency normalised per axis so that
    anisotropic grids are judged as square ones (``nl6``'s headroom on square grids)."""
    power = _periodic_power(x, walls)
    kx, ky = _frequencies(power.shape[-2:])
    radius = torch.sqrt((kx / (power.shape[-2] / 2)) ** 2 + (ky / (power.shape[-1] / 2)) ** 2)
    return (power * (radius > 2 / 3)).sum(dim=(-2, -1)) / power.sum(dim=(-2, -1)).clamp_min(1e-300)
