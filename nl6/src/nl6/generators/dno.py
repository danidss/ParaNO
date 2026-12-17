"""The Dirichlet-Neumann operator ``G(eta)psi`` of deep-water free-surface waves, by the higher-order spectral method, on seas
spun up by the Zakharov flow."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..spectral import DIMS, Grid, generator, normalize_rms, pad, random_field, relative_l2, truncate, truncation_tail, uniform
from .systems import accepted_draws as accepted_samples


@dataclass(frozen=True)
class DirichletNeumannParams:
    """A sea is redrawn unless order ``hos_order + 2`` agrees to ``accuracy_tolerance`` and checks C3 and C6d hold: non-linear
    focusing leaves a few draws in a thousand whose target reaches past the stored Nyquist."""

    resolution: int = 128
    evaluation_resolution: int = 256
    store_resolution: int = 64
    length: float = 2 * math.pi
    gravity: float = 1.0
    peak_wavenumber: float = 4.0
    peak_enhancement: float = 3.3
    width_below_peak: float = 0.07
    width_above_peak: float = 0.09
    k_min: float = 1.0
    k_max: float = 12.0
    spreading: float = math.pi / 4
    steepness_min: float = 0.04
    steepness_max: float = 0.07
    spin_order: int = 5
    ramp_periods: float = 5.0
    spin_periods: float = 10.0
    steps_per_period: int = 126
    state_cutoff: float = 16.0
    hos_order: int = 14
    accuracy_tolerance: float = 1e-5
    tail_tolerance: float = 1e-6
    defect_tolerance: float = 1e-6
    max_attempts: int = 12

    @property
    def peak_period(self) -> float:
        return 2 * math.pi / math.sqrt(self.gravity * self.peak_wavenumber)

    @property
    def dt(self) -> float:
        return self.peak_period / self.steps_per_period


class Surface:
    def __init__(self, grid: Grid, order: int, cutoff: float = math.inf) -> None:
        self.grid, self.order = grid, int(order)
        self.dealias = grid.dealias * (grid.k_abs <= cutoff).to(torch.float64)
        self.abs_powers = [grid.k_abs**p for p in range(self.order + 2)]
        self.factorials = [float(math.factorial(j)) for j in range(self.order + 2)]

    def spectral(self, field: Tensor) -> Tensor:
        return self.grid.spectral(field) * self.dealias

    def real(self, spectrum: Tensor) -> Tensor:
        return self.grid.real(spectrum)

    def gradient(self, spectrum: Tensor) -> tuple[Tensor, Tensor]:
        return self.real(self.grid.ikx * spectrum), self.real(self.grid.iky * spectrum)


def vertical_velocity(eta: Tensor, psi_hat: Tensor, surface: Surface) -> Tensor:
    order = surface.order
    phi_hat = [psi_hat]
    eta_powers = [torch.ones_like(eta), eta]
    for term in range(1, order):
        eta_powers.append(eta_powers[-1] * eta)
        contribution = torch.zeros_like(eta)
        for j in range(1, term + 1):
            contribution = contribution - eta_powers[j] / surface.factorials[j] * surface.real(surface.abs_powers[j] * phi_hat[term - j])
        phi_hat.append(surface.spectral(contribution))
    result = torch.zeros_like(eta)
    for term in range(order):
        for j in range(order - term):
            result = result + eta_powers[j] / surface.factorials[j] * surface.real(surface.abs_powers[j + 1] * phi_hat[term])
    return result


def dirichlet_neumann(eta: Tensor, psi_hat: Tensor, surface: Surface) -> Tensor:
    eta_x, eta_y = surface.gradient(surface.spectral(eta))
    psi_x, psi_y = surface.gradient(psi_hat)
    return vertical_velocity(eta, psi_hat, surface) * (1.0 + eta_x**2 + eta_y**2) - (eta_x * psi_x + eta_y * psi_y)


def first_correction(eta: Tensor, psi: Tensor, grid: Grid) -> Tensor:
    """Craig and Sulem's quadratic term."""
    psi_hat = grid.spectral(psi)
    psi_x, psi_y = grid.real(grid.ikx * psi_hat), grid.real(grid.iky * psi_hat)
    divergence = grid.real(grid.ikx * grid.spectral(eta * psi_x) + grid.iky * grid.spectral(eta * psi_y))
    return -divergence - grid.real(grid.k_abs * grid.spectral(eta * grid.real(grid.k_abs * psi_hat)))


def nonlinear_flux(eta: Tensor, psi: Tensor, grid: Grid, order: int) -> Tensor:
    psi_hat = grid.spectral(psi)
    return dirichlet_neumann(eta, psi_hat, Surface(grid, order)) - grid.real(grid.k_abs * psi_hat)


def zakharov_rhs(state: tuple[Tensor, Tensor], surface: Surface, gravity: float, ramp: float = 1.0) -> tuple[Tensor, Tensor]:
    """The non-linear terms are scaled by ``ramp``, so the spin-up switches them on gradually."""
    eta_hat, psi_hat = state
    eta = surface.real(eta_hat)
    eta_x, eta_y = surface.gradient(eta_hat)
    psi_x, psi_y = surface.gradient(psi_hat)
    vertical = vertical_velocity(eta, psi_hat, surface)
    slope = eta_x**2 + eta_y**2
    flux = vertical * (1.0 + slope) - (eta_x * psi_x + eta_y * psi_y)
    if ramp == 1.0:
        return surface.spectral(flux), surface.spectral(-gravity * eta - 0.5 * (psi_x**2 + psi_y**2) + 0.5 * vertical**2 * (1.0 + slope))
    bernoulli = -0.5 * (psi_x**2 + psi_y**2) + 0.5 * vertical**2 * (1.0 + slope)
    linear = surface.real(surface.grid.k_abs * psi_hat)
    return surface.spectral(linear + ramp * (flux - linear)), surface.spectral(ramp * bernoulli - gravity * eta)


def jonswap_amplitude(grid: Grid, params: DirichletNeumannParams) -> Tensor:
    """Divided by ``|k|`` because ``S`` is a density in polar wavenumbers."""
    k = grid.k_abs.clamp_min(1e-12)
    omega, omega_peak = torch.sqrt(params.gravity * k), math.sqrt(params.gravity * params.peak_wavenumber)
    width = torch.where(omega <= omega_peak, torch.full_like(omega, params.width_below_peak), torch.full_like(omega, params.width_above_peak))
    enhancement = params.peak_enhancement ** torch.exp(-((omega - omega_peak) ** 2) / (2 * width**2 * omega_peak**2))
    frequency_spectrum = omega**-5 * torch.exp(-1.25 * (omega_peak / omega) ** 4) * enhancement
    wavenumber_spectrum = frequency_spectrum * 0.5 * torch.sqrt(params.gravity / k)
    band = ((grid.k_abs >= params.k_min) & (grid.k_abs <= params.k_max)).to(torch.float64)
    angle = torch.atan2(grid.ky, grid.kx.abs())
    spreading = torch.where(angle.abs() <= params.spreading, torch.cos(math.pi * angle / (2 * params.spreading)), torch.zeros_like(angle))
    amplitude = torch.sqrt(wavenumber_spectrum / k) * band * spreading
    amplitude.reshape(-1)[0] = 0.0
    return amplitude


def jonswap_sea_state(generators: list[torch.Generator], grid: Grid, params: DirichletNeumannParams) -> tuple[Tensor, Tensor]:
    eta = random_field(jonswap_amplitude(grid, params), generators)
    steepness = uniform(generators, params.steepness_min, params.steepness_max, device=eta.device)
    eta_hat = grid.spectral(normalize_rms(eta, steepness / params.peak_wavenumber))
    transfer = -1j * torch.sign(grid.kx) * torch.sqrt(params.gravity / grid.k_abs.clamp_min(1e-12))
    return eta_hat, transfer * eta_hat * (grid.k_abs > 0)


def hamiltonian(state: tuple[Tensor, Tensor], surface: Surface, gravity: float) -> Tensor:
    eta, psi = surface.real(state[0]), surface.real(state[1])
    return 0.5 * (psi * dirichlet_neumann(eta, state[1], surface)).mean(dim=DIMS) + 0.5 * gravity * (eta**2).mean(dim=DIMS)


def spin_up_sea(state: tuple[Tensor, Tensor], grid: Grid, params: DirichletNeumannParams,
                energies: dict[str, Tensor] | None = None) -> tuple[Tensor, Tensor]:
    surface = Surface(grid, params.spin_order)
    low_pass = grid.dealias * (grid.k_abs <= params.state_cutoff).to(torch.float64)
    dt, ramp_time = params.dt, params.ramp_periods * params.peak_period
    steps, ramp_steps = int(round(params.spin_periods * params.steps_per_period)), int(round(params.ramp_periods * params.steps_per_period))

    def ramp(t: float) -> float:
        return 1.0 - math.exp(-((t / ramp_time) ** 4))

    def shifted(increment, factor):
        return tuple(s + factor * i for s, i in zip(state, increment))

    if energies is not None:
        energies["start"] = hamiltonian(state, surface, params.gravity)
    for step in range(steps):
        t = step * dt
        k1 = zakharov_rhs(state, surface, params.gravity, ramp(t))
        k2 = zakharov_rhs(shifted(k1, dt / 2), surface, params.gravity, ramp(t + dt / 2))
        k3 = zakharov_rhs(shifted(k2, dt / 2), surface, params.gravity, ramp(t + dt / 2))
        k4 = zakharov_rhs(shifted(k3, dt), surface, params.gravity, ramp(t + dt))
        state = tuple((s + dt / 6 * (a + 2 * b + 2 * c + d)) * low_pass for s, a, b, c, d in zip(state, k1, k2, k3, k4))
        if energies is not None and step + 1 == ramp_steps:
            energies["ramped"] = hamiltonian(state, surface, params.gravity)
    if energies is not None:
        energies["end"] = hamiltonian(state, surface, params.gravity)
    return state


def spun_up_surface(generators: list[torch.Generator], params: DirichletNeumannParams, device=None,
                    energies: dict[str, Tensor] | None = None) -> tuple[Tensor, Tensor]:
    grid = Grid(params.resolution, params.length, device)
    eta_hat, psi_hat = spin_up_sea(jonswap_sea_state(generators, grid, params), grid, params, energies)
    return grid.real(eta_hat), grid.real(psi_hat)


def evaluate_target(eta: Tensor, psi: Tensor, params: DirichletNeumannParams, *, resolution: int | None = None,
                    order: int | None = None) -> Tensor:
    grid = Grid(params.evaluation_resolution if resolution is None else resolution, params.length, eta.device)
    return nonlinear_flux(pad(eta, grid.resolution), pad(psi, grid.resolution), grid, params.hos_order if order is None else order)


def probe_generators(seed: int, indices: list[int], probe: int) -> list[torch.Generator]:
    """Keyed apart from the sample draws, so probing never changes a sample."""
    return [generator(seed, index, 10**6 + probe) for index in indices]


def self_adjointness_defect(eta: Tensor, psi: Tensor, params: DirichletNeumannParams, seed: int, indices: list[int]) -> Tensor:
    grid = Grid(params.evaluation_resolution, params.length, eta.device)
    surface = Surface(grid, params.hos_order)
    fine = pad(eta, grid.resolution)
    amplitude = ((grid.k_abs <= params.state_cutoff) & (grid.k_abs > 0)).to(torch.float64)
    a, b = (random_field(amplitude, probe_generators(seed, indices, probe)) for probe in (1, 2))
    forward = (b * dirichlet_neumann(fine, grid.spectral(a), surface)).mean(dim=DIMS)
    backward = (a * dirichlet_neumann(fine, grid.spectral(b), surface)).mean(dim=DIMS)
    return (forward - backward).abs() / torch.maximum(forward.abs(), backward.abs())


def generate_dirichlet_neumann(n_samples: int, *, seed: int = 0, params: DirichletNeumannParams = DirichletNeumannParams(),
                               device=None, batch_size: int = 16) -> dict[str, np.ndarray]:
    store = params.store_resolution

    def produce(indices: list[int], attempts: list[int]) -> tuple[dict[str, Tensor], Tensor]:
        eta, psi = spun_up_surface([generator(seed, i, a) for i, a in zip(indices, attempts)], params, device)
        fine = evaluate_target(eta, psi, params)
        target = truncate(fine, store)
        finer = truncate(evaluate_target(eta, psi, params, order=params.hos_order + 2), store)
        accepted = ((relative_l2(target, finer) <= params.accuracy_tolerance)
                    & (truncation_tail(fine, store) <= params.tail_tolerance))
        kept = accepted.nonzero().flatten().tolist()
        if kept:
            defect = self_adjointness_defect(eta[kept], psi[kept], params, seed, [indices[position] for position in kept])
            accepted[kept] = defect <= params.defect_tolerance
        inputs = truncate(torch.stack([eta, psi], dim=1), store)
        return {"inputs": inputs.float().cpu(), "targets": target.unsqueeze(1).float().cpu()}, accepted.cpu()

    arrays = accepted_samples(n_samples, batch_size, params.max_attempts, produce)
    return {key: value.numpy() for key, value in arrays.items()}
