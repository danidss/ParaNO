"""Surface quasi-geostrophic turbulence: ``d_t theta + u . grad theta = -nu (-Lap)^p theta`` with ``u = grad_perp psi``, ``psi_hat = -|k|^-1 theta_hat``."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..spectral import DIMS, Grid, band_amplitude, generator, integrating_factor_rk4, normalize_rms, random_field
from .systems import System

SIGN_CONVENTION = "psi_hat = -|k|^-1 theta_hat; u = (-d_y psi, d_x psi)"


@dataclass(frozen=True)
class SQGParams:
    resolution: int = 128
    store_resolution: int = 64
    length: float = 2 * math.pi
    hyperviscous_power: int = 4
    dissipation_wavenumber: float = 20.0
    init_peak: float = 6.0
    init_width: float = 3.0
    init_k_max: float = 16.0
    init_rms: float = 1.0
    dt: float = 0.005
    spin_up: float = 2.0
    record_step: float = 0.5
    frames: int = 20

    @property
    def viscosity(self) -> float:
        """Balances damping and advection at ``k_d`` for unit velocity."""
        return self.dissipation_wavenumber ** (1 - 2 * self.hyperviscous_power)


class SQGSystem(System):
    """Integrating-factor RK4, so the hyperviscous dissipation is exact; advection is dealiased by the 2/3 rule."""

    def __init__(self, params: SQGParams, resolution: int | None = None, *, dt: float | None = None,
                 viscosity: float | None = None, advection: bool = True, device=None) -> None:
        self.params = params
        self.resolution = params.resolution if resolution is None else int(resolution)
        self.dt, self.record_step, self.spin_up = params.dt if dt is None else dt, params.record_step, params.spin_up
        self.viscosity = params.viscosity if viscosity is None else viscosity
        self.advection = advection
        self.grid = grid = Grid(self.resolution, params.length, device)
        k = grid.k_abs
        self.minus_inverse = torch.where(k > 0, -1.0 / k.clamp_min(1e-12), torch.zeros_like(k)).to(torch.complex128)
        self.dissipation_symbol = k ** (2 * params.hyperviscous_power)
        decay = -self.viscosity * self.dissipation_symbol
        self.exp_full, self.exp_half = torch.exp(decay * self.dt).to(torch.complex128), torch.exp(decay * self.dt / 2).to(torch.complex128)

    def velocity(self, theta_hat: Tensor) -> tuple[Tensor, Tensor]:
        psi_hat = self.minus_inverse * theta_hat
        return self.grid.real(-self.grid.iky * psi_hat), self.grid.real(self.grid.ikx * psi_hat)

    def nonlinear(self, theta_hat: Tensor) -> Tensor:
        if not self.advection:
            return torch.zeros_like(theta_hat)
        grid = self.grid
        u, v = self.velocity(theta_hat)
        return -grid.dealias * grid.spectral(u * grid.real(grid.ikx * theta_hat) + v * grid.real(grid.iky * theta_hat))

    def step(self, theta_hat: Tensor) -> Tensor:
        return integrating_factor_rk4(theta_hat, dt=self.dt, exp_full=self.exp_full, exp_half=self.exp_half, nonlinear=self.nonlinear)

    def fields(self, theta_hat: Tensor) -> Tensor:
        return self.grid.real(theta_hat).unsqueeze(1)

    def from_fields(self, fields: Tensor) -> Tensor:
        return self.grid.spectral(fields[:, 0])

    def initial(self, generators: list[torch.Generator]) -> Tensor:
        p = self.params
        amplitude = band_amplitude(self.grid.k_abs, peak=p.init_peak, width=p.init_width, k_min=1e-9, k_max=p.init_k_max)
        return self.grid.spectral(normalize_rms(random_field(amplitude, generators), p.init_rms))

    def energy(self, theta_hat: Tensor) -> Tensor:
        return 0.5 * theta_hat.abs().square().sum(dim=DIMS) / self.resolution**4

    def dissipation(self, theta_hat: Tensor) -> Tensor:
        return self.viscosity * (self.dissipation_symbol * theta_hat.abs().square()).sum(dim=DIMS) / self.resolution**4

    def mean(self, theta_hat: Tensor) -> Tensor:
        return theta_hat[..., 0, 0].real / self.resolution**2

    def buoyancy_variance_invariants(self, theta_hat: Tensor) -> tuple[Tensor, Tensor]:
        """Both conserved by the inviscid Galerkin-truncated flow, which check C6c tests."""
        power = theta_hat.abs().square()
        return power.sum(dim=DIMS) / self.resolution**4, (-self.minus_inverse.real * power).sum(dim=DIMS) / self.resolution**4


def generate_sqg(n_samples: int, *, seed: int = 0, params: SQGParams = SQGParams(), device=None,
                 batch_size: int = 64) -> dict[str, np.ndarray]:
    system = SQGSystem(params, device=device)
    trajectories = []
    for start in range(0, n_samples, batch_size):
        generators = [generator(seed, index, 0) for index in range(start, min(start + batch_size, n_samples))]
        state = system.spin(system.initial(generators))
        trajectories.append(system.record(state, params.frames, params.store_resolution)[1].float().cpu())
    return {"trajectories": torch.cat(trajectories).numpy(), "attempts": np.ones(n_samples, dtype=np.int32)}
