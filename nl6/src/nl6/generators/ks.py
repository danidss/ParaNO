"""Isotropic 2-D Kuramoto-Sivashinsky: ``d_t u + Lap u + Lap^2 u + 1/2 |grad u|^2 = 0`` with the mean removed."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..spectral import DIMS, Grid, band_amplitude, etdrk4_coefficients, generator, normalize_rms, random_field
from .systems import System


@dataclass(frozen=True)
class KuramotoSivashinskyParams:
    """``dt = 0.0125``: at 0.025 the worst of 24 samples changed by 1.6e-4 when the step was halved, above C1's 1e-4."""

    resolution: int = 128
    store_resolution: int = 64
    length: float = 16 * math.pi
    contour_points: int = 32
    init_peak: float = 0.5
    init_width: float = 10.0
    init_k_max: float = 1.0
    init_rms: float = 1e-2
    dt: float = 0.0125
    spin_up: float = 300.0
    record_step: float = 1.0
    frames: int = 20


class KuramotoSivashinskySystem(System):
    """ETDRK4 on ``|k|^2 - |k|^4``; the field is made real and mean-free again after every step, against round-off drift."""

    def __init__(self, params: KuramotoSivashinskyParams, resolution: int | None = None, *, dt: float | None = None,
                 nonlinear: bool = True, track_imaginary: bool = False, device=None) -> None:
        self.params = params
        self.resolution = params.resolution if resolution is None else int(resolution)
        self.dt, self.record_step, self.spin_up = params.dt if dt is None else dt, params.record_step, params.spin_up
        self.grid = grid = Grid(self.resolution, params.length, device)
        self.linear = grid.k_abs**2 - grid.k_abs**4
        self.coefficients = etdrk4_coefficients(self.linear, self.dt, params.contour_points)
        self.mean_free = (grid.k_abs > 0).to(torch.float64)
        self.with_nonlinear, self.track_imaginary = nonlinear, track_imaginary
        self.imaginary: Tensor | None = None

    def nonlinear(self, u_hat: Tensor) -> Tensor:
        if not self.with_nonlinear:
            return torch.zeros_like(u_hat)
        grid = self.grid
        u_x, u_y = grid.real(grid.ikx * u_hat), grid.real(grid.iky * u_hat)
        return -0.5 * grid.dealias * self.mean_free * grid.spectral(u_x * u_x + u_y * u_y)

    def step(self, u_hat: Tensor) -> Tensor:
        exp_full, exp_half, q, f1, f2, f3 = self.coefficients
        n_u = self.nonlinear(u_hat)
        a = exp_half * u_hat + q * n_u
        n_a = self.nonlinear(a)
        b = exp_half * u_hat + q * n_a
        n_b = self.nonlinear(b)
        c = exp_half * a + q * (2 * n_b - n_u)
        n_c = self.nonlinear(c)
        field = torch.fft.ifftn((exp_full * u_hat + n_u * f1 + 2 * (n_a + n_b) * f2 + n_c * f3) * self.mean_free, dim=DIMS)
        if self.track_imaginary:
            ratio = torch.linalg.vector_norm(field.imag, dim=DIMS) / torch.linalg.vector_norm(field.real, dim=DIMS).clamp_min(1e-300)
            self.imaginary = ratio if self.imaginary is None else torch.maximum(self.imaginary, ratio)
        return self.grid.spectral(field.real)

    def fields(self, u_hat: Tensor) -> Tensor:
        return self.grid.real(u_hat).unsqueeze(1)

    def from_fields(self, fields: Tensor) -> Tensor:
        return self.grid.spectral(fields[:, 0]) * self.mean_free

    def initial(self, generators: list[torch.Generator]) -> Tensor:
        """Small and on the largest scales: the spin-up carries it onto the attractor."""
        p = self.params
        amplitude = band_amplitude(self.grid.k_abs, peak=p.init_peak, width=p.init_width, k_min=1e-9, k_max=p.init_k_max)
        return self.grid.spectral(normalize_rms(random_field(amplitude, generators), p.init_rms))

    def mean(self, u_hat: Tensor) -> Tensor:
        return u_hat[..., 0, 0].real / self.resolution**2


def generate_kuramoto_sivashinsky(n_samples: int, *, seed: int = 0, params: KuramotoSivashinskyParams = KuramotoSivashinskyParams(),
                                  device=None, batch_size: int = 64) -> dict[str, np.ndarray]:
    system = KuramotoSivashinskySystem(params, device=device)
    trajectories = []
    for start in range(0, n_samples, batch_size):
        generators = [generator(seed, index, 0) for index in range(start, min(start + batch_size, n_samples))]
        state = system.spin(system.initial(generators))
        trajectories.append(system.record(state, params.frames, params.store_resolution)[1].float().cpu())
    return {"trajectories": torch.cat(trajectories).numpy(), "attempts": np.ones(n_samples, dtype=np.int32)}
