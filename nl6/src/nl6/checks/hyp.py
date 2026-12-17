from __future__ import annotations

import dataclasses
import math
import time

import torch
from torch import Tensor

from ..generators import hyp
from ..spectral import DIMS, Grid, energy_fraction_above, octave_fractions, pad, relative_l2, truncate, truncation_tail
from .report import Report, Samples, Zero, band_cutoff, batches


def check_hyp(samples: Samples, device, batch_size: int, indices: list[int]) -> Report:
    report, params = Report(samples, indices), samples.params
    store = params.store_resolution
    stored = samples.arrays["targets"]
    grid, finer = Grid(params.resolution, params.length, device), Grid(2 * params.resolution, params.length, device)
    neo_hookean = dataclasses.replace(params, shear_moduli=(1.0,), stretch_exponents=(2.0,))
    modulus = params.small_strain_modulus
    seconds, evaluated = 0.0, 0
    for batch_number, batch in enumerate(batches(indices, batch_size)):
        attempts = samples.attempts[batch].tolist()
        displacement = hyp.sample_displacement(samples.seed, batch, [a - 1 for a in attempts], grid, params)
        if device is not None and torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        force = hyp.stress_divergence(displacement, grid, params)
        if device is not None and torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        seconds, evaluated = seconds + time.perf_counter() - start, evaluated + len(batch)
        target = truncate(force, store)
        report.put("reproduction", batch, relative_l2(target.float().double(), stored[batch].to(device).double()))
        refined = hyp.stress_divergence(tuple(pad(u, finer.resolution) for u in displacement), finer, params)
        report.put("C1", batch, relative_l2(truncate(refined, store), target))
        del refined
        report.put("C3", batch, truncation_tail(force, store))
        report.put("headroom", batch, energy_fraction_above(target, band_cutoff(store)))
        gradient = hyp.deformation_gradient(displacement, grid)
        stretch_1, stretch_2, phi, theta = hyp.principal_stretches(gradient)
        rebuilt = torch.stack(hyp.rotated_diagonal(stretch_1, stretch_2, phi, theta), dim=1)
        report.put("C6a", batch, relative_l2(rebuilt, torch.stack(gradient, dim=1)))
        report.put("C6b", batch, relative_l2(torch.stack(energy_derivative(gradient, params), dim=1), torch.stack(hyp.piola_stress(gradient, params), dim=1)))
        f_xx, f_xy, f_yx, f_yy = gradient
        jacobian = f_xx * f_yy - f_xy * f_yx
        inverse_transpose = (f_yy / jacobian, -f_yx / jacobian, -f_xy / jacobian, f_xx / jacobian)
        closed_form = torch.stack([f - jacobian**-2 * g for f, g in zip(gradient, inverse_transpose)], dim=1)
        report.put("C6c", batch, relative_l2(torch.stack(hyp.piola_stress(gradient, neo_hookean), dim=1), closed_form))
        small = tuple(1e-4 * u for u in displacement)
        divergence = grid.spectral(grid.gradient(small[0])[0] + grid.gradient(small[1])[1])
        linear = torch.stack([modulus * grid.real(-(grid.k_abs**2) * grid.spectral(u)) + 3 * modulus * grid.real(ik * divergence)
                              for u, ik in zip(small, (grid.ikx, grid.iky))], dim=1)
        report.put("C6d", batch, relative_l2(hyp.stress_divergence(small, grid, params), linear))
        report.put("C6e", batch, acoustic_minimum(gradient, params))
        report.put("stretch_min", batch, stretch_2.amin(dim=DIMS))
        report.put("stretch_max", batch, stretch_1.amax(dim=DIMS))
        report.put("stretch_rms_deviation", batch, ((stretch_1 - 1) ** 2 + (stretch_2 - 1) ** 2).mean(dim=DIMS).sqrt())
        if batch_number == 0:
            report.diagnostics["octave_fractions_target"] = octave_fractions(target).mean(dim=0).tolist()
            report.diagnostics["octave_fractions_input"] = octave_fractions(truncate(torch.stack(displacement, dim=1), store)).mean(dim=0).tolist()
    report.check("C1", "evaluation at twice the grid, projected to the stored grid", threshold=1e-4)
    report.check("C3", "truncation tail: fine-grid target energy discarded by projection", threshold=1e-6)
    report.check("headroom", "target energy above 2/3 of the stored Nyquist (reported)")
    report.check("reproduction", "relative L2 between the stored target and a fresh evaluation (reported)")
    report.check("C6a", "SVD reconstruction ||U S V^T - F|| / ||F||", threshold=1e-12)
    report.check("C6b", "analytic P against central differences of W, relative", threshold=1e-8)
    report.check("C6c", "neo-Hookean case: the SVD stress against the closed form F - J^-2 F^-T, relative", threshold=1e-12)
    report.check("C6d", "small-strain limit: displacement x 1e-4 against mu_L Lap u + 3 mu_L grad div u", threshold=1e-3)
    report.check("C6e", "strong ellipticity: smallest acoustic-tensor eigenvalue over 36 directions and every grid point",
                 statistic="min", threshold=0.0, relation=">=")
    report.check("stretch_min", "smallest stretch per sample (reported)", statistic="min")
    report.check("stretch_max", "largest stretch per sample (reported)")
    report.check("stretch_rms_deviation", "RMS stretch deviation per sample (reported)", statistic="median")
    attempts = samples.attempts.double()
    report.diagnostics["solver_seconds_per_sample"] = seconds / max(evaluated, 1)
    report.diagnostics["rejection_rate"] = float((attempts - 1).sum() / attempts.sum())
    report.diagnostics["redraws"] = {"total": int((attempts - 1).sum()), "samples_redrawn": int((attempts > 1).sum()),
                                     "largest_attempts": int(attempts.max())}

    report.null("trivial", Zero(samples.task), keep=True, batch_size=batch_size, device=device)
    lame = fit_linear_elasticity(samples.split(samples.train)["inputs"], samples.split(samples.train)["targets"], params, device)
    symbol = report.null("mean_symbol", LinearElasticity(lame, params, device), keep=True, batch_size=batch_size, device=device,
                         shear_modulus=lame[0], lame_sum=lame[1])
    floor = max(report.checks["C1"]["value"], math.sqrt(report.checks["C3"]["value"]))
    report.check("C4", "distance of the target to fitted linear elasticity, test mean, against 10x the data floor",
                 value=symbol["score"], threshold=10 * floor, relation=">=")
    return report


def energy_derivative(gradient, params: hyp.HyperelasticityParams, step: float = 1e-6):
    """Central differences, independent of the analytic stress that check C6b tests."""
    derivative = []
    for index in range(4):
        forward, backward = list(gradient), list(gradient)
        forward[index], backward[index] = gradient[index] + step, gradient[index] - step
        energies = [hyp.strain_energy(*hyp.principal_stretches(tuple(m))[:2], params) for m in (forward, backward)]
        derivative.append((energies[0] - energies[1]) / (2 * step))
    return tuple(derivative)


def acoustic_minimum(gradient, params: hyp.HyperelasticityParams, step: float = 1e-6, directions: int = 36) -> Tensor:
    tangent = [[None] * 4 for _ in range(4)]
    for d in range(4):
        forward, backward = list(gradient), list(gradient)
        forward[d], backward[d] = gradient[d] + step, gradient[d] - step
        plus, minus = hyp.piola_stress(tuple(forward), params), hyp.piola_stress(tuple(backward), params)
        for c in range(4):
            tangent[c][d] = (plus[c] - minus[c]) / (2 * step)
    smallest = None
    for angle in torch.arange(directions, dtype=torch.float64) * math.pi / directions:
        n = (math.cos(float(angle)), math.sin(float(angle)))

        def acoustic(i: int, k: int) -> Tensor:
            return sum(tangent[2 * i + j][2 * k + l] * n[j] * n[l] for j in range(2) for l in range(2))

        q11, q22, q12 = acoustic(0, 0), acoustic(1, 1), 0.5 * (acoustic(0, 1) + acoustic(1, 0))
        eigenvalue = 0.5 * (q11 + q22) - torch.sqrt((0.5 * (q11 - q22)) ** 2 + q12**2)
        value = eigenvalue.amin(dim=DIMS)
        smallest = value if smallest is None else torch.minimum(smallest, value)
    return smallest


def _linear_elastic_features(displacement: Tensor, grid: Grid) -> tuple[Tensor, Tensor]:
    spectra = grid.spectral(displacement.double())
    laplacian = grid.real(-(grid.k_abs**2) * spectra)
    divergence = grid.ikx * spectra[:, 0] + grid.iky * spectra[:, 1]
    return laplacian, torch.stack([grid.real(grid.ikx * divergence), grid.real(grid.iky * divergence)], dim=1)


def fit_linear_elasticity(inputs: Tensor, targets: Tensor, params: hyp.HyperelasticityParams, device, batch_size: int = 64) -> tuple[float, float]:
    grid = Grid(inputs.shape[-1], params.length, device)
    gram, moment = torch.zeros(2, 2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
    for start in range(0, len(inputs), batch_size):
        laplacian, grad_div = _linear_elastic_features(inputs[start : start + batch_size].to(device), grid)
        target = targets[start : start + batch_size].to(device).double()
        features = [laplacian, grad_div]
        for i in range(2):
            moment[i] += float((features[i] * target).sum())
            for j in range(2):
                gram[i, j] += float((features[i] * features[j]).sum())
    solution = torch.linalg.solve(gram, moment)
    return float(solution[0]), float(solution[1])


class LinearElasticity:
    def __init__(self, lame: tuple[float, float], params: hyp.HyperelasticityParams, device) -> None:
        self.lame, self.params, self.device = lame, params, device

    def __call__(self, x: Tensor) -> Tensor:
        laplacian, grad_div = _linear_elastic_features(x, Grid(x.shape[-1], self.params.length, x.device))
        return (self.lame[0] * laplacian + self.lame[1] * grad_div).to(x.dtype)
