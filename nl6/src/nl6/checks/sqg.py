from __future__ import annotations

from collections.abc import Callable

import torch

from ..generators import sqg
from ..generators.systems import SolverModel
from ..spectral import generator, integrate_samples
from .report import Report, Samples
from .rollout import RolloutSpec, rollout_common_checks, rollout_nulls, rollout_truth


def check_sqg(samples: Samples, device, batch_size: int, indices: list[int]) -> Report:
    report, params = Report(samples, indices), samples.params
    systems: dict = {}

    def build(context, resolution=None, dt=None, **options):
        return sqg.SQGSystem(params, resolution, dt=dt, device=device, **options)

    class Monitor:
        def __init__(self, system):
            self.system, self.energy, self.dissipation, self.mean = system, [], [], []

        def __call__(self, state):
            self.energy.append(self.system.energy(state))
            self.dissipation.append(self.system.dissipation(state))
            self.mean.append(self.system.mean(state))

        def results(self):
            energy, dissipation = torch.stack(self.energy, dim=1), torch.stack(self.dissipation, dim=1)
            change = energy[:, -1] - energy[:, 0]
            budget = (change + integrate_samples(dissipation, self.system.dt)).abs() / change.abs()
            mean = torch.stack(self.mean, dim=1)
            return {"C6b": budget, "C6a": (mean - mean[:, :1]).abs().amax(dim=1)}

    spec = RolloutSpec(
        context=lambda batch, attempts, device: {"generators": [generator(samples.seed, i, a - 1) for i, a in zip(batch, attempts)]},
        build=build, initial=lambda system, context: system.initial(context["generators"]),
        refinements={"dt_halved": {"dt": params.dt / 2}, "grid_doubled": {"resolution": 2 * params.resolution, "dt": params.dt / 2}},
        monitor=Monitor)
    rollout_truth(samples, report, spec, device=device, batch_size=batch_size, indices=indices)
    floor = rollout_common_checks(report, spec.refinements)
    report.check("C6a", "drift of the mean of theta over the window", threshold=1e-12)
    report.check("C6b", "energy budget d/dt 1/2|theta|^2 = -nu|(-Lap)^2 theta|^2 over the window, relative residual", threshold=1e-3)

    inviscid = sqg.SQGSystem(params, viscosity=0.0, device=device)
    batch = indices[: min(batch_size, len(indices))]
    state = inviscid.initial([generator(samples.seed, i, a - 1) for i, a in zip(batch, samples.attempts[batch].tolist())])
    before = inviscid.buoyancy_variance_invariants(state)
    state = inviscid.advance(state, int(round(0.5 / params.dt)))
    after = inviscid.buoyancy_variance_invariants(state)
    drift = torch.maximum(((after[0] - before[0]) / before[0]).abs(), ((after[1] - before[1]) / before[1]).abs())
    report.check("C6c", "inviscid run over t in [0, 0.5]: relative change of <theta^2> and <theta |k|^-1 theta>", values=drift, threshold=1e-6)

    def cached(resolution: int, **options) -> Callable:
        key = (resolution, tuple(sorted(options.items())))
        if key not in systems:
            systems[key] = sqg.SQGSystem(params, resolution, device=device, **options)
        return lambda static: systems[key]

    rollout_nulls(samples, report, mean_symbol=SolverModel(cached(params.resolution, advection=False), 1),
                  solver=lambda resolution: SolverModel(cached(resolution), 1), device=device, batch_size=batch_size, floor_keys=floor)
    return report
