"""Ogden hyperelasticity: the internal force ``u -> Div P(I + Grad u)`` of an incompressible rubber sheet in plane stress."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..spectral import DIMS, Grid, band_amplitude, generator, random_field, truncate, uniform
from .systems import accepted_draws as accepted_samples

Matrix = tuple[Tensor, Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class HyperelasticityParams:
    """Ogden's three-term rubber fit. A shape whose smallest stretch is below ``admissible_stretch`` is redrawn at the same
    stretch draw, so redraws leave the stretch distribution uniform."""

    resolution: int = 512
    store_resolution: int = 128
    length: float = 2 * math.pi
    shear_moduli: tuple[float, ...] = (1.0, 0.0019048, -0.015873)
    stretch_exponents: tuple[float, ...] = (1.3, 5.0, -2.0)
    stretch_rms_min: float = 0.10
    stretch_rms_max: float = 0.25
    admissible_stretch: float = 0.36
    max_attempts: int = 200
    init_peak: float = 3.0
    init_width: float = 1.0
    init_k_min: float = 1.0
    init_k_max: float = 6.0

    @property
    def small_strain_modulus(self) -> float:
        return 0.5 * sum(m * a for m, a in zip(self.shear_moduli, self.stretch_exponents))


def deformation_gradient(displacement: tuple[Tensor, Tensor], grid: Grid) -> Matrix:
    dx_ux, dy_ux = grid.gradient(displacement[0])
    dx_uy, dy_uy = grid.gradient(displacement[1])
    return 1.0 + dx_ux, dy_ux, dx_uy, 1.0 + dy_uy


def principal_stretches(gradient: Matrix) -> Matrix:
    f_xx, f_xy, f_yx, f_yy = gradient
    mean_diagonal, half_difference = 0.5 * (f_xx + f_yy), 0.5 * (f_xx - f_yy)
    mean_off, half_curl = 0.5 * (f_yx + f_xy), 0.5 * (f_yx - f_xy)
    rotation, stretch = torch.hypot(mean_diagonal, half_curl), torch.hypot(half_difference, mean_off)
    angle_stretch, angle_rotation = torch.atan2(mean_off, half_difference), torch.atan2(half_curl, mean_diagonal)
    return rotation + stretch, rotation - stretch, 0.5 * (angle_rotation + angle_stretch), 0.5 * (angle_stretch - angle_rotation)


def rotated_diagonal(first: Tensor, second: Tensor, phi: Tensor, theta: Tensor) -> Matrix:
    cos_phi, sin_phi, cos_theta, sin_theta = torch.cos(phi), torch.sin(phi), torch.cos(theta), torch.sin(theta)
    return (first * cos_phi * cos_theta + second * sin_phi * sin_theta,
            first * cos_phi * sin_theta - second * sin_phi * cos_theta,
            first * sin_phi * cos_theta - second * cos_phi * sin_theta,
            first * sin_phi * sin_theta + second * cos_phi * cos_theta)


def strain_energy(stretch_1: Tensor, stretch_2: Tensor, params: HyperelasticityParams) -> Tensor:
    energy = torch.zeros_like(stretch_1)
    for modulus, exponent in zip(params.shear_moduli, params.stretch_exponents):
        energy = energy + modulus / exponent * (stretch_1**exponent + stretch_2**exponent + (stretch_1 * stretch_2) ** -exponent - 3.0)
    return energy


def piola_stress(gradient: Matrix, params: HyperelasticityParams) -> Matrix:
    stretch_1, stretch_2, phi, theta = principal_stretches(gradient)
    work_1, work_2 = torch.zeros_like(stretch_1), torch.zeros_like(stretch_2)
    for modulus, exponent in zip(params.shear_moduli, params.stretch_exponents):
        slaved = (stretch_1 * stretch_2) ** -exponent
        work_1 = work_1 + modulus * (stretch_1 ** (exponent - 1.0) - slaved / stretch_1)
        work_2 = work_2 + modulus * (stretch_2 ** (exponent - 1.0) - slaved / stretch_2)
    return rotated_diagonal(work_1, work_2, phi, theta)


def stress_divergence(displacement: tuple[Tensor, Tensor], grid: Grid, params: HyperelasticityParams) -> Tensor:
    stress = piola_stress(deformation_gradient(displacement, grid), params)
    force_x = grid.gradient(stress[0])[0] + grid.gradient(stress[1])[1]
    force_y = grid.gradient(stress[2])[0] + grid.gradient(stress[3])[1]
    return torch.stack([force_x, force_y], dim=1)


def stretch_measures(displacement: tuple[Tensor, Tensor], grid: Grid) -> tuple[Tensor, Tensor]:
    stretch_1, stretch_2, _, _ = principal_stretches(deformation_gradient(displacement, grid))
    return ((stretch_1 - 1.0) ** 2 + (stretch_2 - 1.0) ** 2).mean(dim=DIMS).sqrt(), stretch_2.amin(dim=DIMS)


def place_stretch(base: tuple[Tensor, Tensor], target: Tensor, grid: Grid, iterations: int = 40) -> tuple[Tensor, Tensor]:
    def scaled(scale: Tensor) -> tuple[Tensor, Tensor]:
        return base[0] * scale.view(-1, 1, 1), base[1] * scale.view(-1, 1, 1)

    low, high = torch.zeros_like(target), torch.ones_like(target)
    for _ in range(60):
        deviation, _ = stretch_measures(scaled(high), grid)
        if bool((deviation >= target).all()):
            break
        high = torch.where(deviation < target, high * 1.5, high)
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        too_far = stretch_measures(scaled(middle), grid)[0] > target
        high, low = torch.where(too_far, middle, high), torch.where(too_far, low, middle)
    return scaled(0.5 * (low + high))


def displacement_shape(generators: list[torch.Generator], grid: Grid, params: HyperelasticityParams) -> tuple[Tensor, Tensor]:
    amplitude = band_amplitude(grid.k_abs, peak=params.init_peak, width=params.init_width,
                               k_min=params.init_k_min, k_max=params.init_k_max)
    base = random_field(amplitude, generators), random_field(amplitude, generators)
    peak = torch.stack([component.abs().amax(dim=DIMS) for component in base]).amax(dim=0).clamp_min(1e-30)
    return base[0] / peak.view(-1, 1, 1), base[1] / peak.view(-1, 1, 1)


def stretch_draws(seed: int, indices: list[int], params: HyperelasticityParams, device=None) -> Tensor:
    return uniform([generator(seed, index) for index in indices], params.stretch_rms_min, params.stretch_rms_max, device=device)


def sample_displacement(seed: int, indices: list[int], attempts: list[int], grid: Grid, params: HyperelasticityParams) -> tuple[Tensor, Tensor]:
    shape = displacement_shape([generator(seed, index, attempt) for index, attempt in zip(indices, attempts)], grid, params)
    return place_stretch(shape, stretch_draws(seed, indices, params, grid.k_abs.device), grid)


def generate_hyperelasticity(n_samples: int, *, seed: int = 0, params: HyperelasticityParams = HyperelasticityParams(),
                             device=None, batch_size: int = 8) -> dict[str, np.ndarray]:
    grid = Grid(params.resolution, params.length, device)

    def produce(indices: list[int], attempts: list[int]) -> tuple[dict[str, Tensor], Tensor]:
        displacement = sample_displacement(seed, indices, attempts, grid, params)
        admissible = stretch_measures(displacement, grid)[1] >= params.admissible_stretch
        inputs = truncate(torch.stack(displacement, dim=1), params.store_resolution)
        targets = truncate(stress_divergence(displacement, grid, params), params.store_resolution)
        return {"inputs": inputs.float().cpu(), "targets": targets.float().cpu()}, admissible.cpu()

    arrays = accepted_samples(n_samples, batch_size, params.max_attempts, produce)
    return {key: value.numpy() for key, value in arrays.items()}
