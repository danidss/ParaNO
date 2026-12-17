from __future__ import annotations

import math
import time

import torch
from torch import Tensor

from ..generators import dno
from ..spectral import (DIMS, Grid, energy_fraction_above, generator, octave_fractions, pad, relative_l2, truncate,
                        truncation_tail)
from .report import Report, Samples, Zero, band_cutoff, batches


def check_dno(samples: Samples, device, batch_size: int, indices: list[int]) -> Report:
    report, params = Report(samples, indices), samples.params
    store, evaluation = params.store_resolution, params.evaluation_resolution
    stored = samples.arrays["targets"]
    seconds, evaluated = 0.0, 0
    for batch_number, batch in enumerate(batches(indices, batch_size)):
        attempts = samples.attempts[batch].tolist()
        energies: dict = {}
        eta, psi = dno.spun_up_surface([generator(samples.seed, i, a - 1) for i, a in zip(batch, attempts)], params, device, energies)
        if device is not None and torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fine = dno.evaluate_target(eta, psi, params)
        if device is not None and torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        seconds, evaluated = seconds + time.perf_counter() - start, evaluated + len(batch)
        target = truncate(fine, store)
        report.put("reproduction", batch, relative_l2(target.float().double(), stored[batch, 0].to(device).double()))
        report.put("C1a", batch, relative_l2(truncate(dno.evaluate_target(eta, psi, params, order=params.hos_order + 2), store), target))
        report.put("C1b", batch, relative_l2(truncate(dno.evaluate_target(eta, psi, params, resolution=2 * evaluation), store), target))
        report.put("C3", batch, truncation_tail(fine, store))
        report.put("headroom", batch, energy_fraction_above(target, band_cutoff(store)))
        grid = Grid(evaluation, params.length, device)
        surface = dno.Surface(grid, params.hos_order)
        eta_fine, psi_fine = pad(eta, evaluation), pad(psi, evaluation)
        psi_hat = grid.spectral(psi_fine)
        flux = dno.dirichlet_neumann(eta_fine, psi_hat, surface)
        flat = grid.real(grid.k_abs * psi_hat)
        constant = dno.dirichlet_neumann(eta_fine, grid.spectral(torch.ones_like(eta_fine)), surface)
        report.put("C6a", batch, torch.linalg.vector_norm(constant, dim=DIMS) / torch.linalg.vector_norm(flux, dim=DIMS))
        report.put("C6b", batch, relative_l2(dno.dirichlet_neumann(torch.zeros_like(eta_fine), psi_hat, surface), flat))
        report.put("C6c", batch, (psi_fine * flux).mean(dim=DIMS) / (psi_fine * flat).mean(dim=DIMS))
        report.put("C6d", batch, dno.self_adjointness_defect(eta, psi, params, samples.seed, batch))
        report.put("C6e_ramp", batch, (energies["ramped"] - energies["start"]) / energies["start"])
        report.put("C6e_free", batch, (energies["end"] - energies["ramped"]) / energies["ramped"])
        report.put("steepness", batch, params.peak_wavenumber * eta.pow(2).mean(dim=DIMS).sqrt())
        report.put("skewness", batch, eta.pow(3).mean(dim=DIMS) / eta.pow(2).mean(dim=DIMS) ** 1.5)
        if batch_number == 0:
            report.diagnostics["octave_fractions_target"] = octave_fractions(target).mean(dim=0).tolist()
            report.diagnostics["octave_fractions_eta"] = octave_fractions(truncate(eta, store)).mean(dim=0).tolist()
    report.check("C1a", "order 14 against 16, per sample (also enforced at generation)", threshold=params.accuracy_tolerance)
    report.check("C1b", "evaluation at twice the grid, projected to the stored grid", threshold=1e-6)
    report.check("C3", "truncation tail: fine-grid target energy discarded by projection (also enforced at generation)",
                 threshold=params.tail_tolerance)
    report.check("headroom", "target energy above 2/3 of the stored Nyquist (reported)")
    report.check("reproduction", "relative L2 between the stored target and a fresh evaluation (reported)")
    report.check("C6a", "||G(eta) 1|| / ||G(eta) psi||", threshold=1e-14)
    report.check("C6b", "G(0) psi against |D| psi, relative", threshold=1e-14)
    report.check("C6c", "positivity: <psi, G(eta) psi> / <psi, |D| psi>, smallest", statistic="min", threshold=0.0, relation=">=")
    report.check("C6d", "self-adjointness defect on probes band-limited like the state (also enforced at generation)",
                 threshold=params.defect_tolerance)
    report.check("C6e_ramp", "relative Hamiltonian change over the ramped spin-up (reported)")
    report.check("C6e_free", "relative Hamiltonian change over the unramped spin-up (reported)")
    report.check("steepness", "k_p eta_rms after spin-up (reported)", statistic="median")
    report.check("skewness", "eta skewness after spin-up (reported)", statistic="median")
    report.diagnostics["solver_seconds_per_sample"] = seconds / max(evaluated, 1)
    attempts = samples.attempts.double()
    report.diagnostics["redraws"] = {"total": int((attempts - 1).sum()), "samples_redrawn": int((attempts > 1).sum()),
                                     "largest_attempts": int(attempts.max())}

    report.null("trivial", Zero(samples.task), keep=True, batch_size=batch_size, device=device)
    symbol = report.null("mean_symbol", QuadraticDirichletNeumann(params, device), keep=True, batch_size=batch_size, device=device)
    floor = max(report.checks["C1a"]["value"], report.checks["C1b"]["value"], math.sqrt(report.checks["C3"]["value"]))
    report.check("C4", "distance of the target to the quadratic Craig-Sulem term, test mean, against 10x the data floor",
                 value=symbol["score"], threshold=10 * floor, relation=">=")
    return report


class QuadraticDirichletNeumann:
    """The DNO mean-symbol baseline, on twice the stored grid, where its quadratic products do not alias."""

    def __init__(self, params: dno.DirichletNeumannParams, device) -> None:
        self.grid = Grid(2 * params.store_resolution, params.length, device)

    def __call__(self, x: Tensor) -> Tensor:
        eta, psi = (pad(x[:, c].double(), self.grid.resolution) for c in range(2))
        return truncate(dno.first_correction(eta, psi, self.grid), x.shape[-1]).unsqueeze(1).to(x.dtype)
