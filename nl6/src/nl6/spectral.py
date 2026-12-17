from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import Tensor

DIMS = (-2, -1)


def generator(*key: int) -> torch.Generator:
    """Keyed on the CPU, so a sample's draws depend neither on the device nor on the batch it is in. SeedSequence
    ignores trailing zeros, so the keys ``(seed, i)`` and ``(seed, i, 0)`` are one stream: HYP's stretch draw shares
    it with the shape of its attempt 0. That is harmless, since the stretch draw is tied only to the shape's normals at
    flat positions 0 and 8, the mean mode and |k| = 8, where HYP's band is zero."""
    state = np.random.SeedSequence([int(k) for k in key]).generate_state(1, np.uint64)[0]
    return torch.Generator().manual_seed(int(state >> np.uint64(1)))


def wavenumbers(shape: Sequence[int], *, length: float, device=None) -> tuple[Tensor, ...]:
    axes = [torch.fft.fftfreq(n, d=length / n, device=device, dtype=torch.float64) * (2 * math.pi) for n in shape]
    return tuple(torch.meshgrid(*axes, indexing="ij"))


def dealias_mask(shape: Sequence[int], *, device=None) -> Tensor:
    """Orszag's 2/3 rule."""
    keep = torch.ones(tuple(shape), dtype=torch.float64, device=device)
    for axis, n in enumerate(shape):
        modes = torch.fft.fftfreq(n, d=1.0 / n, device=device)
        view = [1] * len(shape)
        view[axis] = n
        keep = keep * (modes.abs() <= (2 / 3) * (n // 2)).to(torch.float64).view(view)
    return keep


class Grid:
    def __init__(self, resolution: int, length: float = 2 * math.pi, device=None) -> None:
        self.resolution = int(resolution)
        self.kx, self.ky = wavenumbers((resolution, resolution), length=length, device=device)
        self.k_abs = torch.sqrt(self.kx**2 + self.ky**2)
        self.ikx = 1j * self.kx.to(torch.complex128)
        self.iky = 1j * self.ky.to(torch.complex128)
        self.dealias = dealias_mask((resolution, resolution), device=device)

    def spectral(self, field: Tensor) -> Tensor:
        return torch.fft.fftn(field.to(torch.complex128), dim=DIMS)

    def real(self, spectrum: Tensor) -> Tensor:
        return torch.fft.ifftn(spectrum, dim=DIMS).real

    def gradient(self, field: Tensor) -> tuple[Tensor, Tensor]:
        spectrum = self.spectral(field)
        return self.real(self.ikx * spectrum), self.real(self.iky * spectrum)


def band_amplitude(k_abs: Tensor, *, peak: float, width: float, k_min: float, k_max: float) -> Tensor:
    amplitude = torch.exp(-0.5 * ((k_abs - peak) / max(width, 1e-12)) ** 2)
    amplitude = amplitude * ((k_abs >= k_min) & (k_abs <= k_max)).to(amplitude.dtype)
    amplitude.reshape(-1)[0] = 0.0
    return amplitude


def random_field(amplitude: Tensor, generators: Sequence[torch.Generator]) -> Tensor:
    shape = tuple(amplitude.shape)
    noise = torch.stack([
        torch.complex(torch.randn(shape, generator=g, dtype=torch.float64), torch.randn(shape, generator=g, dtype=torch.float64))
        for g in generators
    ]).to(amplitude.device)
    dims = tuple(range(1, len(shape) + 1))
    return torch.fft.ifftn(noise * amplitude * math.prod(shape), dim=dims).real


def uniform(generators: Sequence[torch.Generator], low: float, high: float, *, device=None) -> Tensor:
    draws = torch.stack([torch.rand((), generator=g, dtype=torch.float64) for g in generators])
    return (draws * (high - low) + low).to(device)


def normalize_rms(field: Tensor, target: Tensor | float) -> Tensor:
    dims = tuple(range(1, field.ndim))
    rms = field.pow(2).mean(dim=dims, keepdim=True).sqrt().clamp_min(1e-30)
    target = torch.as_tensor(target, dtype=field.dtype, device=field.device)
    return field * target.reshape(-1, *([1] * (field.ndim - 1))) / rms


def truncate(fields: Tensor, size: int) -> Tensor:
    """Drops the coarse grid's Nyquist modes, which alias their own conjugates (the paper's projection)."""
    fine = fields.shape[-1]
    if size > fine or fine % size:
        raise ValueError(f"Cannot truncate a {fine} grid to {size}.")
    if size == fine:
        return fields
    spectrum = torch.fft.fftn(fields.double(), dim=DIMS)
    coarse = spectrum.new_zeros((*fields.shape[:-2], size, size))
    keep = size // 2
    for rows in (slice(None, keep), slice(1 - keep, None)):
        for columns in (slice(None, keep), slice(1 - keep, None)):
            coarse[..., rows, columns] = spectrum[..., rows, columns]
    return torch.fft.ifftn(coarse * (size**2 / fine**2), dim=DIMS).real.to(fields.dtype)


def pad(fields: Tensor, size: int) -> Tensor:
    coarse = fields.shape[-1]
    spectrum = torch.fft.fftshift(torch.fft.fftn(fields.to(torch.complex128), dim=DIMS), dim=DIMS)
    padded = spectrum.new_zeros((*fields.shape[:-2], size, size))
    start = (size - coarse) // 2
    padded[..., start : start + coarse, start : start + coarse] = spectrum
    return torch.fft.ifftn(torch.fft.ifftshift(padded, dim=DIMS) * (size / coarse) ** 2, dim=DIMS).real


def relative_l2(prediction: Tensor, target: Tensor) -> Tensor:
    dims = tuple(range(1, target.ndim))
    return torch.linalg.vector_norm(prediction - target, dim=dims) / torch.linalg.vector_norm(target, dim=dims)


def rk4(state: tuple[Tensor, ...], *, dt: float, rhs: Callable[[tuple[Tensor, ...]], tuple[Tensor, ...]]) -> tuple[Tensor, ...]:
    def shifted(increment, factor):
        return tuple(s + factor * i for s, i in zip(state, increment))

    k1 = rhs(state)
    k2 = rhs(shifted(k1, dt / 2))
    k3 = rhs(shifted(k2, dt / 2))
    k4 = rhs(shifted(k3, dt))
    return tuple(s + dt / 6 * (a + 2 * b + 2 * c + d) for s, a, b, c, d in zip(state, k1, k2, k3, k4))


def integrating_factor_rk4(u_hat: Tensor, *, dt: float, exp_full: Tensor, exp_half: Tensor,
                           nonlinear: Callable[[Tensor], Tensor]) -> Tensor:
    n1 = nonlinear(u_hat)
    n2 = nonlinear(exp_half * (u_hat + dt / 2 * n1))
    n3 = nonlinear(exp_half * u_hat + dt / 2 * n2)
    n4 = nonlinear(exp_full * u_hat + dt * exp_half * n3)
    return exp_full * u_hat + dt / 6 * (exp_full * n1 + 2 * exp_half * (n2 + n3) + n4)


def record_schedule(t_end: float, dt: float, record_step: float) -> tuple[int, int, int]:
    interval = int(round(record_step / dt))
    if interval < 1 or abs(interval * dt - record_step) > 1e-9 * record_step:
        raise ValueError(f"record_step={record_step} must be a whole multiple of dt={dt}.")
    records = int(round(t_end / record_step))
    return records * interval, interval, records


def resize(fields: Tensor, size: int) -> Tensor:
    current = fields.shape[-1]
    if size == current:
        return fields
    return truncate(fields, size) if size < current else pad(fields, size)


def etdrk4_coefficients(linear: Tensor, dt: float, points: int = 32) -> tuple[Tensor, ...]:
    """Kassam and Trefethen's contour integrals, which avoid the cancellation of the direct formulas at small ``dt L``."""
    roots = torch.exp(1j * math.pi * (torch.arange(1, points + 1, dtype=torch.float64, device=linear.device) - 0.5) / points)
    shifted = dt * linear.to(torch.complex128).unsqueeze(-1) + roots
    exponential = torch.exp(shifted)

    def mean(values: Tensor) -> Tensor:
        return (dt * values.mean(dim=-1)).real.to(torch.complex128)

    return (torch.exp(dt * linear).to(torch.complex128), torch.exp(dt * linear / 2).to(torch.complex128),
            mean((torch.exp(shifted / 2) - 1) / shifted),
            mean((-4 - shifted + exponential * (4 - 3 * shifted + shifted**2)) / shifted**3),
            mean((2 + shifted + exponential * (shifted - 2)) / shifted**3),
            mean((-4 - 3 * shifted - shifted**2 + exponential * (4 - shifted)) / shifted**3))


def integrate_samples(values: Tensor, spacing: float) -> Tensor:
    """Simpson's rule closed by the 3/8 rule, so any number of samples keeps fourth order."""
    intervals = values.shape[-1] - 1
    if intervals < 2:
        return 0.5 * spacing * values.sum(dim=-1)

    def simpson(part: Tensor) -> Tensor:
        if part.shape[-1] < 3:
            return torch.zeros_like(part[..., 0])
        return spacing / 3 * (part[..., 0] + part[..., -1] + 4 * part[..., 1:-1:2].sum(dim=-1) + 2 * part[..., 2:-1:2].sum(dim=-1))

    if intervals % 2 == 0:
        return simpson(values)
    tail = values[..., -4:]
    return simpson(values[..., :-3]) + 3 * spacing / 8 * (tail[..., 0] + 3 * tail[..., 1] + 3 * tail[..., 2] + tail[..., 3])


def _power(fields: Tensor) -> Tensor:
    power = torch.fft.fftn(fields.double(), dim=DIMS).abs().square()
    return power.reshape(len(fields), -1, *fields.shape[-2:]).sum(dim=1)


def radial_index(size: int, device=None) -> Tensor:
    axis = torch.fft.fftfreq(size, d=1.0 / size, device=device).to(torch.float64)
    return torch.sqrt(axis.view(-1, 1) ** 2 + axis.view(1, -1) ** 2)


def octave_bands(size: int) -> list[tuple[int, int]]:
    largest, bands, low = math.sqrt(2) * (size // 2), [], 1
    while low <= largest:
        bands.append((low, 2 * low))
        low *= 2
    return bands


def octave_fractions(fields: Tensor) -> Tensor:
    power = _power(fields)
    radius = radial_index(fields.shape[-1], fields.device)
    total = power.sum(dim=DIMS).clamp_min(1e-300)
    return torch.stack([(power * ((radius >= low) & (radius < high))).sum(dim=DIMS) / total
                        for low, high in octave_bands(fields.shape[-1])], dim=1)


def octave_errors(prediction: Tensor, target: Tensor) -> Tensor:
    radius = radial_index(target.shape[-1], target.device)
    error = _power(prediction.double() - target.double())
    power = _power(target)
    columns = []
    for low, high in octave_bands(target.shape[-1]):
        band = (radius >= low) & (radius < high)
        reference = (power * band).sum(dim=DIMS)
        columns.append(torch.where(reference > 0, torch.sqrt((error * band).sum(dim=DIMS) / reference.clamp_min(1e-300)),
                                   torch.full_like(reference, math.nan)))
    return torch.stack(columns, dim=1)


def energy_fraction_above(fields: Tensor, cutoff: float) -> Tensor:
    power = _power(fields)
    radius = radial_index(fields.shape[-1], fields.device)
    return (power * (radius > cutoff)).sum(dim=DIMS) / power.sum(dim=DIMS).clamp_min(1e-300)


def truncation_tail(fields: Tensor, size: int) -> Tensor:
    dims = tuple(range(1, fields.ndim))
    kept = truncate(fields, size).double().pow(2).mean(dim=dims)
    return (1.0 - kept / fields.double().pow(2).mean(dim=dims).clamp_min(1e-300)).clamp_min(0.0)
