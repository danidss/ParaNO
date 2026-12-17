"""Constant-Q viscoacoustic waves: ``d_tt p = c^2 [eta (-Lap)^(gamma+1) p + tau d_t (-Lap)^(gamma+1/2) p]`` in a heterogeneous medium."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..spectral import DIMS, Grid, band_amplitude, generator, normalize_rms, random_field, record_schedule, resize, rk4, truncate
from .systems import System


@dataclass(frozen=True)
class ViscoacousticParams:
    """Zhu and Harris' decoupled constant-Q equation."""

    resolution: int = 128
    store_resolution: int = 64
    length: float = 2 * math.pi
    reference_speed: float = 1.0
    reference_frequency: float = 8.0
    q_min: float = 8.0
    q_max: float = 120.0
    speed_contrast: float = 0.25
    medium_k_max: float = 6.0
    expansion_order: int = 4
    init_peak: float = 6.0
    init_width: float = 2.0
    init_k_min: float = 3.0
    init_k_max: float = 10.0
    init_amplitude: float = 1.0
    dt: float = 0.01
    t_end: float = 1.2
    record_step: float = 0.06

    @property
    def frames(self) -> int:
        return int(round(self.t_end / self.record_step))

    @property
    def mean_order(self) -> float:
        """The expansion centre: ``gamma`` at the log-centre of the quality-factor range, which balances its error over the range."""
        quality = math.exp(0.5 * (math.log(self.q_min) + math.log(self.q_max)))
        return math.atan(1.0 / quality) / math.pi


class FractionalLaplacians:
    """``(-Lap)^(s + delta(x))`` as ``|k|^(2s) sum_m (2 delta ln|k|)^m / m!``: a varying order through constant-order FFTs."""

    def __init__(self, grid: Grid, mean_order: float, expansion_order: int) -> None:
        self.grid, self.mean_order, self.expansion_order = grid, float(mean_order), int(expansion_order)
        nonzero = grid.k_abs > 0
        k = grid.k_abs.clamp_min(1e-12)
        log_k = torch.where(nonzero, torch.log(k), torch.zeros_like(k))
        self.stacks = {}
        for name, exponent in (("wave", mean_order + 1.0), ("damping", mean_order + 0.5)):
            base = torch.where(nonzero, k ** (2.0 * exponent), torch.zeros_like(k))
            self.stacks[name] = torch.stack([base * log_k**m for m in range(self.expansion_order + 1)]).to(torch.complex128)

    def apply(self, field: Tensor, excess: Tensor, which: str) -> Tensor:
        terms = self.grid.real(self.stacks[which].unsqueeze(0) * self.grid.spectral(field).unsqueeze(1))
        weight = torch.ones_like(excess)
        result = terms[:, 0].clone()
        for m in range(1, self.expansion_order + 1):
            weight = weight * (2.0 * excess) / m
            result = result + weight * terms[:, m]
        return result


def constant_q_coefficients(quality: Tensor, reference_speed: Tensor, params: ViscoacousticParams) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Kjartansson's constant-Q model at the reference frequency."""
    gamma = torch.atan(1.0 / quality) / math.pi
    omega = params.reference_frequency
    eta = -(reference_speed ** (2.0 * gamma)) * omega ** (-2.0 * gamma) * torch.cos(math.pi * gamma)
    tau = -(reference_speed ** (2.0 * gamma - 1.0)) * omega ** (-2.0 * gamma) * torch.sin(math.pi * gamma)
    return gamma, eta, tau, reference_speed * torch.cos(0.5 * math.pi * gamma)


def draw_medium(generators: list[torch.Generator], laplacians: FractionalLaplacians, params: ViscoacousticParams) -> dict[str, Tensor]:
    amplitude = band_amplitude(laplacians.grid.k_abs, peak=2.0, width=3.0, k_min=1e-9, k_max=params.medium_k_max)

    def unit_field() -> Tensor:
        field = random_field(amplitude, generators)
        return field / field.abs().amax(dim=DIMS, keepdim=True).clamp_min(1e-30)

    reference_speed = params.reference_speed * (1.0 + params.speed_contrast * unit_field())
    log_min, log_max = math.log(params.q_min), math.log(params.q_max)
    quality = torch.exp(0.5 * (log_min + log_max) + 0.5 * (log_max - log_min) * unit_field())
    gamma, eta, tau, speed = constant_q_coefficients(quality, reference_speed, params)
    return {"reference_speed": reference_speed, "quality": quality, "gamma": gamma, "eta": eta, "tau": tau,
            "speed_squared": speed**2, "excess": gamma - laplacians.mean_order}


def viscoacoustic_rhs(state: tuple[Tensor, Tensor], laplacians: FractionalLaplacians, medium: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    pressure, velocity = state
    restoring = medium["eta"] * laplacians.apply(pressure, medium["excess"], "wave")
    damping = medium["tau"] * laplacians.apply(velocity, medium["excess"], "damping")
    grid = laplacians.grid
    return velocity, grid.real(grid.dealias * grid.spectral(medium["speed_squared"] * (restoring + damping)))


def initial_pressure(generators: list[torch.Generator], grid: Grid, params: ViscoacousticParams) -> tuple[Tensor, Tensor]:
    amplitude = band_amplitude(grid.k_abs, peak=params.init_peak, width=params.init_width,
                               k_min=params.init_k_min, k_max=params.init_k_max)
    pressure = normalize_rms(random_field(amplitude, generators), params.init_amplitude)
    return pressure, torch.zeros_like(pressure)


def simulate_waves(state: tuple[Tensor, Tensor], laplacians: FractionalLaplacians, medium: dict[str, Tensor],
                   params: ViscoacousticParams, dt: float | None = None) -> Tensor:
    dt = params.dt if dt is None else dt
    total, interval, _ = record_schedule(params.t_end, dt, params.record_step)
    frames = []
    for step in range(1, total + 1):
        state = rk4(state, dt=dt, rhs=lambda s: viscoacoustic_rhs(s, laplacians, medium))
        if step % interval == 0:
            frames.append(truncate(torch.stack(state, dim=1), params.store_resolution))
    return torch.stack(frames, dim=1)


def generate_viscoacoustic(n_samples: int, *, seed: int = 0, params: ViscoacousticParams = ViscoacousticParams(),
                           device=None, batch_size: int = 32) -> dict[str, np.ndarray]:
    grid = Grid(params.resolution, params.length, device)
    laplacians = FractionalLaplacians(grid, params.mean_order, params.expansion_order)
    trajectories, static = [], []
    for start in range(0, n_samples, batch_size):
        generators = [generator(seed, index) for index in range(start, min(start + batch_size, n_samples))]
        medium = draw_medium(generators, laplacians, params)
        trajectories.append(simulate_waves(initial_pressure(generators, grid, params), laplacians, medium, params).float().cpu())
        fields = torch.stack([medium["reference_speed"], torch.log(medium["quality"])], dim=1)
        static.append(truncate(fields, params.store_resolution).float().cpu())
    return {"trajectories": torch.cat(trajectories).numpy(), "static": torch.cat(static).numpy()}


MEDIUM_VARIANTS = ("true", "homogeneous", "constant_q", "constant_speed", "lossless", "constant_order")


def medium_from_fields(reference_speed: Tensor, log_quality: Tensor, laplacians: FractionalLaplacians, params: ViscoacousticParams,
                       variant: str = "true") -> dict[str, Tensor]:
    mean_speed = reference_speed.mean(dim=DIMS, keepdim=True).expand_as(reference_speed)
    geometric_quality = torch.exp(log_quality.mean(dim=DIMS, keepdim=True)).expand_as(log_quality)
    speed, quality = reference_speed, torch.exp(log_quality)
    if variant in ("homogeneous", "constant_speed"):
        speed = mean_speed
    if variant in ("homogeneous", "constant_q"):
        quality = geometric_quality
    if variant == "lossless":
        quality = torch.full_like(quality, 1e8)
    gamma, eta, tau, phase_speed = constant_q_coefficients(quality, speed, params)
    excess = torch.zeros_like(gamma) if variant == "constant_order" else gamma - laplacians.mean_order
    return {"reference_speed": speed, "quality": quality, "gamma": gamma, "eta": eta, "tau": tau,
            "speed_squared": phase_speed**2, "excess": excess}


class WaveSystem(System):
    def __init__(self, params: ViscoacousticParams, resolution: int | None = None, *, dt: float | None = None,
                 expansion_order: int | None = None, device=None) -> None:
        self.params = params
        self.resolution = params.resolution if resolution is None else int(resolution)
        self.dt, self.record_step = params.dt if dt is None else dt, params.record_step
        self.grid = Grid(self.resolution, params.length, device)
        order = params.expansion_order if expansion_order is None else expansion_order
        self.laplacians = FractionalLaplacians(self.grid, params.mean_order, order)
        self.medium: dict[str, Tensor] | None = None

    def with_medium(self, medium: dict[str, Tensor]) -> "WaveSystem":
        self.medium = medium
        return self

    def with_fields(self, static: Tensor, variant: str = "true") -> "WaveSystem":
        fields = resize(static, self.resolution)
        return self.with_medium(medium_from_fields(fields[:, 0], fields[:, 1], self.laplacians, self.params, variant))

    def step(self, state: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        return rk4(state, dt=self.dt, rhs=lambda s: viscoacoustic_rhs(s, self.laplacians, self.medium))

    def fields(self, state: tuple[Tensor, Tensor]) -> Tensor:
        return torch.stack(state, dim=1)

    def from_fields(self, fields: Tensor) -> tuple[Tensor, Tensor]:
        return fields[:, 0], fields[:, 1]

    def initial(self, generators: list[torch.Generator]) -> tuple[Tensor, Tensor]:
        return initial_pressure(generators, self.grid, self.params)

    def energies(self, state: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        """The specification's form, and the weighted form, which is what the lossless equation conserves in a heterogeneous medium."""
        pressure, velocity = state
        p_x, p_y = self.grid.gradient(pressure)
        gradient = p_x**2 + p_y**2
        speed_squared = self.medium["speed_squared"]
        stated = 0.5 * (velocity**2 + speed_squared * gradient).mean(dim=DIMS)
        conserved = 0.5 * (velocity**2 / speed_squared + gradient).mean(dim=DIMS)
        return stated, conserved
