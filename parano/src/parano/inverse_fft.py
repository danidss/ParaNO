"""Every inverse real FFT in parano, each with an explicit reading of the self-conjugate columns.

A spectral layer writes arbitrary complex values into the columns of the halved last axis that a real field's spectrum
keeps Hermitian: index 0, and n/2 for even n. Inverse real FFTs need not agree on such input. The CPU keeps each
column's Hermitian part. The published ``nl6/hyp`` and ``the_well/shear_flow`` checkpoints were trained with the two
columns read as a packed pair, as the half-length complex FFT algorithm reads them: cuFFT produced that reading in their
training transforms, and they compute their function only through it. Each function here rewrites those columns into a
Hermitian spectrum by its own rule before ``irfftn`` sees them, so every device and size computes the same function.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

InverseFFT = Callable[[Tensor, tuple[int, ...]], Tensor]


def irfftn_hermitian(spectrum: Tensor, grid: tuple[int, ...]) -> Tensor:
    """The CPU's reading: each self-conjugate column becomes its Hermitian part."""
    spectrum = _padded_to_half_spectrum(spectrum, grid)
    axes = _other_axes(grid)
    zero = _hermitian_part(spectrum[..., 0], axes)
    nyquist = None if grid[-1] % 2 else _hermitian_part(spectrum[..., -1], axes)
    return _irfftn(_with_self_conjugate_columns(spectrum, zero, nyquist), grid)


def irfftn_packed(spectrum: Tensor, grid: tuple[int, ...]) -> Tensor:
    """The reading the ``nl6/hyp`` and ``the_well/shear_flow`` checkpoints were trained with: column 0 becomes
    H(c_0) + i A(c_{n/2}) and column n/2 becomes H(c_{n/2}) + i A(c_0). Padding comes first, so a Nyquist column
    beyond the stored modes still receives column 0's anti-Hermitian part. An odd last axis has no column to pair
    with."""
    if grid[-1] % 2:
        raise ValueError(f"The packed inverse FFT needs an even last axis; got the grid {tuple(grid)}.")
    spectrum = _padded_to_half_spectrum(spectrum, grid)
    axes = _other_axes(grid)
    zero, nyquist = spectrum[..., 0], spectrum[..., -1]
    packed_zero = _hermitian_part(zero, axes) + 1j * _anti_hermitian_part(nyquist, axes)
    packed_nyquist = _hermitian_part(nyquist, axes) + 1j * _anti_hermitian_part(zero, axes)
    return _irfftn(_with_self_conjugate_columns(spectrum, packed_zero, packed_nyquist), grid)


INVERSE_FFTS: dict[str, InverseFFT] = {"hermitian": irfftn_hermitian, "packed": irfftn_packed}


def _padded_to_half_spectrum(spectrum: Tensor, grid: tuple[int, ...]) -> Tensor:
    """Zeros go at the end of each axis, where ``torch.fft.irfftn`` would put them."""
    half = (*grid[:-1], grid[-1] // 2 + 1)
    stored = tuple(spectrum.shape[-len(grid):])
    if any(s > h for s, h in zip(stored, half)):
        raise ValueError(f"A spectrum of shape {stored} exceeds the half-spectrum {half} of the grid {tuple(grid)}.")
    widths = [width for s, h in zip(reversed(stored), reversed(half)) for width in (0, h - s)]
    return F.pad(spectrum, widths) if any(widths) else spectrum


def _other_axes(grid: tuple[int, ...]) -> tuple[int, ...]:
    """The axes of a column, which lacks the last axis of the grid."""
    return tuple(range(1 - len(grid), 0))


def _conjugate_reflection(column: Tensor, axes: tuple[int, ...]) -> Tensor:
    """conj(c[-k]): the entry a real field's spectrum would hold opposite each k."""
    if axes:
        column = torch.roll(torch.flip(column, axes), shifts=(1,) * len(axes), dims=axes)
    return column.conj()


def _hermitian_part(column: Tensor, axes: tuple[int, ...]) -> Tensor:
    return (column + _conjugate_reflection(column, axes)) / 2


def _anti_hermitian_part(column: Tensor, axes: tuple[int, ...]) -> Tensor:
    return (column - _conjugate_reflection(column, axes)) / 2


def _with_self_conjugate_columns(spectrum: Tensor, zero: Tensor, nyquist: Tensor | None) -> Tensor:
    """A new tensor, so the caller's spectrum is left as it was."""
    if nyquist is None:
        return torch.cat([zero.unsqueeze(-1), spectrum[..., 1:]], dim=-1)
    return torch.cat([zero.unsqueeze(-1), spectrum[..., 1:-1], nyquist.unsqueeze(-1)], dim=-1)


def _irfftn(spectrum: Tensor, grid: tuple[int, ...]) -> Tensor:
    return torch.fft.irfftn(spectrum, s=grid, dim=tuple(range(-len(grid), 0)))
