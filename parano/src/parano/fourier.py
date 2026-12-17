"""Complex weights are stored as real ``(..., 2)`` views."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


def rfft_shape(grid: Sequence[int]) -> tuple[int, ...]:
    return (*grid[:-1], grid[-1] // 2 + 1)


def spatial_dims(x: Tensor, count: int) -> tuple[int, ...]:
    return tuple(range(x.ndim - count, x.ndim))


def wavenumbers(grid: Sequence[int], *, device=None, dtype=torch.float64) -> Tensor:
    axes = []
    for axis, n in enumerate(grid):
        if axis == len(grid) - 1:
            axes.append(torch.arange(n // 2 + 1, device=device, dtype=dtype))
        else:
            k = torch.arange(n, device=device, dtype=dtype)
            axes.append(torch.where(k < (n + 1) // 2, k, k - n))
    return torch.sqrt(sum(g**2 for g in torch.meshgrid(*axes, indexing="ij")))


@dataclass(frozen=True)
class ModeWindow:
    """The modes a kernel acts on, in storage order: on each axis the first ``ahead`` rfft coefficients, then the last
    ``behind``. ``zero`` is the position of wavenumber 0 in a stored frequency profile."""

    grid: tuple[int, ...]
    ahead: tuple[int, ...]
    behind: tuple[int, ...]
    zero: tuple[int, ...]

    @staticmethod
    @functools.cache
    def of(grid: tuple[int, ...], modes: tuple[int, ...]) -> ModeWindow:
        """``modes`` wavenumbers per axis, centred on 0, except on the halved last axis, which starts at 0. A coarser
        grid keeps those it has, so a model runs at any resolution."""
        ahead, behind, zero = [], [], []
        for axis, (n, m) in enumerate(zip(grid, modes)):
            last = axis == len(grid) - 1
            ahead.append(min(m, n // 2 + 1) if last else min(m - m // 2, (n + 1) // 2))
            behind.append(0 if last else min(m // 2, n // 2))
            zero.append(0 if last else m // 2)
        return ModeWindow(tuple(grid), tuple(ahead), tuple(behind), tuple(zero))

    def gather(self, spectrum: Tensor) -> Tensor:
        """A view unless an axis keeps both of its ends, so most windows move no data."""
        for dim, ahead, behind, n in self._cut_axes(spectrum):
            head = spectrum.narrow(dim, 0, ahead)
            spectrum = torch.cat([head, spectrum.narrow(dim, n - behind, behind)], dim=dim) if behind else head
        return spectrum

    def scatter(self, kept: Tensor) -> Tensor:
        for dim, ahead, behind, n in self._cut_axes(kept):
            gap = list(kept.shape)
            gap[dim] = n - ahead - behind
            pieces = [kept.narrow(dim, 0, ahead), kept.new_zeros(gap), kept.narrow(dim, ahead, behind)]
            kept = torch.cat(pieces, dim=dim)
        return kept

    def _cut_axes(self, x: Tensor):
        first = x.ndim - len(self.grid)
        for axis, (ahead, behind, n) in enumerate(zip(self.ahead, self.behind, rfft_shape(self.grid))):
            if ahead + behind < n:
                yield first + axis, ahead, behind, n


def frequency_profile(profiles: Sequence[Tensor], window: ModeWindow) -> Tensor:
    """The separable factor ``X_1[..., r, k_1] ... X_d[..., r, k_d]`` of Eq. 3 on the window's modes, in its storage
    order. Each profile is stored centred on wavenumber 0, so a coarser grid reads the same weights at the same
    wavenumbers."""
    out = None
    for axis, profile in enumerate(profiles):
        stored, zero, behind = torch.view_as_complex(profile), window.zero[axis], window.behind[axis]
        piece = stored[..., zero : zero + window.ahead[axis]]
        if behind:
            piece = torch.cat([piece, stored[..., zero - behind : zero]], dim=-1)
        shape = [*piece.shape[:-1]] + [1] * len(profiles)
        shape[piece.ndim - 1 + axis] = piece.shape[-1]
        out = piece.reshape(shape) if out is None else out * piece.reshape(shape)
    return out
