from __future__ import annotations

import math

import torch
from torch import Tensor

from ..generators import vaw
from ..generators.systems import SolverModel
from ..spectral import Grid, generator, relative_l2
from .report import Report, Samples
from .rollout import RolloutSpec, rollout_common_checks, rollout_nulls, rollout_truth


def homogeneous_mode_energy(samples: Samples, device, batch: list[int], floor: float = 1e-12) -> float:
    """In a homogeneous medium every mode is a damped oscillator, so its energy cannot grow; modes under ``floor`` of the
    peak are round-off and ignored."""
    params = samples.params
    system = vaw.WaveSystem(params, device=device)
    generators = [generator(samples.seed, index) for index in batch]
    vaw.draw_medium(generators, system.laplacians, params)
    state = vaw.initial_pressure(generators, system.grid, params)
    worst = -math.inf
    for quality in (params.q_min, math.sqrt(params.q_min * params.q_max), params.q_max):
        speed = torch.full_like(state[0], params.reference_speed)
        medium = vaw.medium_from_fields(speed, torch.full_like(state[0], math.log(quality)), system.laplacians, params)
        excess = float(medium["excess"].reshape(-1)[0])
        stiffness = sum((2.0 * excess) ** m / math.factorial(m) * system.laplacians.stacks["wave"][m]
                        for m in range(params.expansion_order + 1)).real
        weight = 0.5 * float(medium["speed_squared"].reshape(-1)[0]) * abs(float(medium["eta"].reshape(-1)[0]))

        def mode_energy(state) -> Tensor:
            spectra = system.grid.spectral(torch.stack(state, dim=1))
            return 0.5 * spectra[:, 1].abs().square() + weight * stiffness * spectra[:, 0].abs().square()

        system.with_medium(medium)
        current = mode_energy(state)
        alive = current > floor * current.amax()
        for _ in range(params.frames * system.steps_per_record):
            state = system.step(state)
            following = mode_energy(state)
            growth = ((following - current) / current.clamp_min(1e-300))[alive]
            worst = max(worst, float(growth.amax()))
            current = following
    return worst


def check_vaw(samples: Samples, device, batch_size: int, indices: list[int]) -> Report:
    report, params = Report(samples, indices), samples.params

    def context(batch, attempts, device):
        grid = Grid(params.resolution, params.length, device)
        laplacians = vaw.FractionalLaplacians(grid, params.mean_order, params.expansion_order)
        generators = [generator(samples.seed, i) for i in batch]
        medium = vaw.draw_medium(generators, laplacians, params)
        return {"medium": medium, "initial": vaw.initial_pressure(generators, grid, params),
                "static": torch.stack([medium["reference_speed"], torch.log(medium["quality"])], dim=1)}

    def build(context, resolution=None, dt=None, expansion_order=None):
        system = vaw.WaveSystem(params, resolution, dt=dt, expansion_order=expansion_order, device=device)
        if system.resolution == params.resolution:
            return system.with_medium(context["medium"])
        return system.with_fields(context["static"])

    class Monitor:
        def __init__(self, system):
            self.system, self.stated, self.conserved = system, [], []

        def __call__(self, state):
            stated, conserved = self.system.energies(state)
            self.stated.append(stated)
            self.conserved.append(conserved)

        def results(self):
            out = {}
            for key, series in (("energy_weighted_form", self.conserved), ("energy_stated_form", self.stated)):
                series = torch.stack(series, dim=1)
                out[key] = ((series[:, 1:] - series[:, :-1]) / series[:, :-1]).amax(dim=1)
            return out

    def extra(system, context, states, report, batch):
        pressure, velocity = states["half"]
        richer = vaw.FractionalLaplacians(system.grid, params.mean_order, 12)
        medium = context["medium"]
        residual = torch.maximum(
            relative_l2(system.laplacians.apply(pressure, medium["excess"], "wave"), richer.apply(pressure, medium["excess"], "wave")),
            relative_l2(system.laplacians.apply(velocity, medium["excess"], "damping"), richer.apply(velocity, medium["excess"], "damping")))
        report.put("C6b", batch, residual)
        lossless = vaw.medium_from_fields(medium["reference_speed"], torch.log(medium["quality"]), system.laplacians, params, "lossless")
        restoring = lossless["speed_squared"] * lossless["eta"] * system.laplacians.apply(pressure, lossless["excess"], "wave")
        wave = lossless["reference_speed"] ** 2 * system.grid.real(-(system.grid.k_abs**2) * system.grid.spectral(pressure))
        report.put("C6a", batch, relative_l2(restoring, wave))

    spec = RolloutSpec(context=context, build=build, initial=lambda system, context: context["initial"],
                       refinements={"dt_halved": {"dt": params.dt / 2}, "expansion_plus_two": {"expansion_order": params.expansion_order + 2},
                                    "grid_doubled": {"resolution": 2 * params.resolution}},
                       monitor=Monitor, extra=extra)
    rollout_truth(samples, report, spec, device=device, batch_size=batch_size, indices=indices)
    floor = rollout_common_checks(report, spec.refinements)
    report.check("C6a", "lossless limit: Q = 1e8 reduces the restoring term to c0^2 Lap p", threshold=1e-6)
    report.check("C6b", "expansion truncation: order 4 against order 12 applied to the state at frame 10, relative", threshold=1e-6)
    report.check("C6c", "homogeneous medium: largest relative step-to-step increase of a Fourier mode's energy, over Q = 8, 31 and 120",
                 value=homogeneous_mode_energy(samples, device, indices[: min(batch_size, len(indices))]), threshold=1e-12)
    report.check("energy_weighted_form", "heterogeneous medium: largest relative increase of 1/2<(p_t/c)^2> + 1/2<|grad p|^2> (reported)")
    report.check("energy_stated_form", "heterogeneous medium: largest relative increase of 1/2<p_t^2> + 1/2<|c grad p|^2> (reported)")
    systems: dict = {}

    def model(variant: str, resolution: int | None = None) -> SolverModel:
        resolution = params.resolution if resolution is None else resolution
        if resolution not in systems:
            systems[resolution] = vaw.WaveSystem(params, resolution, device=device)
        return SolverModel(lambda static: systems[resolution].with_fields(static, variant), 2)

    rollout_nulls(samples, report, mean_symbol=model("homogeneous"), solver=lambda resolution: model("true", resolution),
                  device=device, batch_size=batch_size, floor_keys=floor)
    for variant in ("lossless", "constant_q", "constant_order", "constant_speed"):
        report.null(variant, model(variant), batch_size=batch_size, device=device)
    return report
