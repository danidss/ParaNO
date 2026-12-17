"""Shear-thinning flow: incompressible flow driven by the Carreau-Yasuda stress divergence ``div(2 mu(gammadot) D(u))``."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..spectral import DIMS, Grid, band_amplitude, generator, integrating_factor_rk4, random_field, record_schedule, truncate
from .systems import System


@dataclass(frozen=True)
class ShearThinningFlowParams:
    """256^2: the non-polynomial viscosity aliases under the 2/3 rule; 128^2 misses C1's 1e-4 (1.3e-3), and 256^2 is 3e-5 from 512^2."""

    resolution: int = 256
    store_resolution: int = 64
    length: float = 2 * math.pi
    mu_zero: float = 1.0
    mu_infinity: float = 0.02
    relaxation: float = 1.0
    power_index: float = 0.4
    yasuda_exponent: float = 2.0
    viscosity_scale: float = 0.025
    reference_fraction: float = 0.5
    init_peak: float = 6.0
    init_width: float = 2.0
    init_k_max: float = 12.0
    init_rms: float = 1.0
    dt: float = 0.002
    t_end: float = 1.0
    record_step: float = 0.05

    @property
    def frames(self) -> int:
        return int(round(self.t_end / self.record_step))


def viscosity(shear_rate: Tensor, params: ShearThinningFlowParams) -> Tensor:
    exponent = params.yasuda_exponent
    thinning = (1.0 + (params.relaxation * shear_rate.abs()) ** exponent) ** ((params.power_index - 1.0) / exponent)
    return params.mu_infinity + (params.mu_zero - params.mu_infinity) * thinning


def strain_rate(velocity: tuple[Tensor, Tensor], grid: Grid) -> tuple[tuple[Tensor, Tensor, Tensor], Tensor]:
    dx_ux, dy_ux = grid.gradient(velocity[0])
    dx_uy, dy_uy = grid.gradient(velocity[1])
    d_xy = 0.5 * (dy_ux + dx_uy)
    return (dx_ux, dy_uy, d_xy), torch.sqrt(2.0 * (dx_ux**2 + dy_uy**2 + 2.0 * d_xy**2))


def leray_project(spectrum: Tensor, grid: Grid) -> Tensor:
    k_squared = (grid.kx**2 + grid.ky**2).clamp_min(1e-30)
    divergence = (grid.kx * spectrum[:, 0] + grid.ky * spectrum[:, 1]) / k_squared
    return torch.stack([spectrum[:, 0] - grid.kx * divergence, spectrum[:, 1] - grid.ky * divergence], dim=1)


def flow_terms(spectrum: Tensor, grid: Grid, params: ShearThinningFlowParams, reference: float) -> tuple[Tensor, Tensor, Tensor]:
    """Only the stress in excess of the ``reference`` viscosity is explicit; the integrating factor treats the reference exactly."""
    u_x, u_y = grid.real(spectrum[:, 0]), grid.real(spectrum[:, 1])
    dx_ux, dy_ux = grid.real(grid.ikx * spectrum[:, 0]), grid.real(grid.iky * spectrum[:, 0])
    dx_uy, dy_uy = grid.real(grid.ikx * spectrum[:, 1]), grid.real(grid.iky * spectrum[:, 1])
    d_xy = 0.5 * (dy_ux + dx_uy)
    shear_rate = torch.sqrt(2.0 * (dx_ux**2 + dy_uy**2 + 2.0 * d_xy**2))
    advection = torch.stack([grid.spectral(u_x * dx_ux + u_y * dy_ux), grid.spectral(u_x * dx_uy + u_y * dy_uy)], dim=1)
    mu = params.viscosity_scale * viscosity(shear_rate, params)
    excess = 2.0 * (mu - reference)
    tau_xx, tau_yy, tau_xy = grid.spectral(excess * dx_ux), grid.spectral(excess * dy_uy), grid.spectral(excess * d_xy)
    stress = torch.stack([grid.ikx * tau_xx + grid.iky * tau_xy, grid.ikx * tau_xy + grid.iky * tau_yy], dim=1)
    return -advection, stress, mu


def initial_flow(generators: list[torch.Generator], grid: Grid, params: ShearThinningFlowParams) -> Tensor:
    amplitude = band_amplitude(grid.k_abs, peak=params.init_peak, width=params.init_width, k_min=1e-9, k_max=params.init_k_max)
    stream = grid.spectral(random_field(amplitude, generators))
    spectrum = torch.stack([grid.iky * stream, -grid.ikx * stream], dim=1)
    speed = (grid.real(spectrum[:, 0]) ** 2 + grid.real(spectrum[:, 1]) ** 2).mean(dim=DIMS).sqrt().clamp_min(1e-30)
    return spectrum * (params.init_rms / speed).view(-1, 1, 1, 1)


def simulate_flow(spectrum: Tensor, grid: Grid, params: ShearThinningFlowParams, dt: float | None = None) -> Tensor:
    dt = params.dt if dt is None else dt
    total, interval, _ = record_schedule(params.t_end, dt, params.record_step)
    reference = params.reference_fraction * params.viscosity_scale * params.mu_zero
    decay = -reference * grid.k_abs**2
    exp_full, exp_half = torch.exp(decay * dt).to(torch.complex128), torch.exp(decay * dt / 2).to(torch.complex128)

    def nonlinear(state: Tensor) -> Tensor:
        advection, stress, _ = flow_terms(state, grid, params, reference)
        return grid.dealias * leray_project(advection + stress, grid)

    frames = []
    for step in range(1, total + 1):
        spectrum = integrating_factor_rk4(spectrum, dt=dt, exp_full=exp_full, exp_half=exp_half, nonlinear=nonlinear)
        if step % interval == 0:
            frames.append(truncate(grid.real(spectrum), params.store_resolution))
    return torch.stack(frames, dim=1)


def generate_shear_thinning_flow(n_samples: int, *, seed: int = 0, params: ShearThinningFlowParams = ShearThinningFlowParams(),
                                 device=None, batch_size: int = 8) -> dict[str, np.ndarray]:
    grid = Grid(params.resolution, params.length, device)
    trajectories = []
    for start in range(0, n_samples, batch_size):
        generators = [generator(seed, index) for index in range(start, min(start + batch_size, n_samples))]
        trajectories.append(simulate_flow(initial_flow(generators, grid, params), grid, params).float().cpu())
    return {"trajectories": torch.cat(trajectories).numpy()}


class FlowSystem(System):
    """The rheologies other than ``carreau`` are the checks' baselines."""

    def __init__(self, params: ShearThinningFlowParams, resolution: int | None = None, *, dt: float | None = None,
                 rheology: str = "carreau", viscosity_scale: float | Tensor | None = None, frozen_viscosity: Tensor | None = None,
                 reference: float | None = None, device=None) -> None:
        self.params = params
        self.resolution = params.resolution if resolution is None else int(resolution)
        self.dt, self.record_step = params.dt if dt is None else dt, params.record_step
        self.grid = grid = Grid(self.resolution, params.length, device)
        self.rheology, self.frozen_viscosity = rheology, frozen_viscosity
        self.scale = params.viscosity_scale if viscosity_scale is None else viscosity_scale
        if isinstance(self.scale, Tensor):
            self.scale = self.scale.to(device=grid.k_abs.device, dtype=torch.float64).view(-1, 1, 1)
        if reference is None:
            peak = float(self.scale.max()) if isinstance(self.scale, Tensor) else float(self.scale)
            reference = params.reference_fraction * peak * params.mu_zero
        self.reference = reference
        self.scaled = None if isinstance(self.scale, Tensor) else dataclasses.replace(params, viscosity_scale=self.scale)
        decay = -reference * grid.k_abs**2
        self.exp_full = torch.exp(decay * self.dt).to(torch.complex128)
        self.exp_half = torch.exp(decay * self.dt / 2).to(torch.complex128)

    def viscosity_field(self, spectrum: Tensor) -> Tensor:
        (_, _, _), shear_rate = strain_rate((self.grid.real(spectrum[:, 0]), self.grid.real(spectrum[:, 1])), self.grid)
        p = self.params
        if self.rheology == "carreau":
            return self.scale * viscosity(shear_rate, p)
        if self.rheology == "newtonian":
            return self.scale * p.mu_zero * torch.ones_like(shear_rate)
        if self.rheology == "mean_field":
            rms = shear_rate.pow(2).mean(dim=DIMS, keepdim=True).sqrt()
            return self.scale * viscosity(rms, p) * torch.ones_like(shear_rate)
        if self.rheology == "frozen":
            return self.frozen_viscosity * torch.ones_like(shear_rate)
        raise ValueError(f"Unknown rheology {self.rheology!r}.")

    def nonlinear(self, spectrum: Tensor) -> Tensor:
        grid = self.grid
        if self.rheology == "carreau" and self.scaled is not None:
            advection, stress, _ = flow_terms(spectrum, grid, self.scaled, self.reference)
            return grid.dealias * leray_project(advection + stress, grid)
        u_x, u_y = grid.real(spectrum[:, 0]), grid.real(spectrum[:, 1])
        dx_ux, dy_ux = grid.real(grid.ikx * spectrum[:, 0]), grid.real(grid.iky * spectrum[:, 0])
        dx_uy, dy_uy = grid.real(grid.ikx * spectrum[:, 1]), grid.real(grid.iky * spectrum[:, 1])
        d_xy = 0.5 * (dy_ux + dx_uy)
        advection = torch.stack([grid.spectral(u_x * dx_ux + u_y * dy_ux), grid.spectral(u_x * dx_uy + u_y * dy_uy)], dim=1)
        excess = 2.0 * (self.viscosity_field(spectrum) - self.reference)
        tau_xx, tau_yy, tau_xy = grid.spectral(excess * dx_ux), grid.spectral(excess * dy_uy), grid.spectral(excess * d_xy)
        stress = torch.stack([grid.ikx * tau_xx + grid.iky * tau_xy, grid.ikx * tau_xy + grid.iky * tau_yy], dim=1)
        return grid.dealias * leray_project(stress - advection, grid)

    def step(self, spectrum: Tensor) -> Tensor:
        return integrating_factor_rk4(spectrum, dt=self.dt, exp_full=self.exp_full, exp_half=self.exp_half, nonlinear=self.nonlinear)

    def fields(self, spectrum: Tensor) -> Tensor:
        return self.grid.real(spectrum)

    def from_fields(self, fields: Tensor) -> Tensor:
        return leray_project(self.grid.spectral(fields), self.grid)

    def initial(self, generators: list[torch.Generator]) -> Tensor:
        return initial_flow(generators, self.grid, self.params)

    def energy(self, spectrum: Tensor) -> Tensor:
        return 0.5 * spectrum.abs().square().sum(dim=(1, 2, 3)) / self.resolution**4

    def dissipation(self, spectrum: Tensor) -> Tensor:
        (d_xx, d_yy, d_xy), _ = strain_rate((self.grid.real(spectrum[:, 0]), self.grid.real(spectrum[:, 1])), self.grid)
        return (2.0 * self.viscosity_field(spectrum) * (d_xx**2 + d_yy**2 + 2.0 * d_xy**2)).mean(dim=DIMS)

    def divergence(self, spectrum: Tensor) -> Tensor:
        grid = self.grid
        divergence = grid.real(grid.ikx * spectrum[:, 0] + grid.iky * spectrum[:, 1])
        gradient = torch.stack([grid.real(grid.ikx * spectrum[:, 0]), grid.real(grid.iky * spectrum[:, 0]),
                                grid.real(grid.ikx * spectrum[:, 1]), grid.real(grid.iky * spectrum[:, 1])], dim=1)
        return torch.linalg.vector_norm(divergence, dim=DIMS) / torch.linalg.vector_norm(gradient, dim=(1, 2, 3))

    def tendency(self, spectrum: Tensor) -> Tensor:
        return self.nonlinear(spectrum) - self.reference * self.grid.k_abs**2 * spectrum


def newtonian_tendency(spectrum: Tensor, grid: Grid, kinematic_viscosity: float) -> Tensor:
    """Written independently of the Carreau-Yasuda solver, so check C6c compares two implementations."""
    u_x, u_y = grid.real(spectrum[:, 0]), grid.real(spectrum[:, 1])
    grad = [[grid.real(ik * spectrum[:, c]) for ik in (grid.ikx, grid.iky)] for c in range(2)]
    advection = torch.stack([grid.spectral(u_x * grad[c][0] + u_y * grad[c][1]) for c in range(2)], dim=1)
    return -grid.dealias * leray_project(advection, grid) - kinematic_viscosity * grid.k_abs**2 * spectrum
