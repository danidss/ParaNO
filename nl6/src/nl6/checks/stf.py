from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import torch
from torch import Tensor

from .. import protocol
from ..generators import stf
from ..generators.systems import SolverModel
from ..spectral import generator, integrate_samples, relative_l2, resize
from ..tasks import Task
from .report import Report, Samples, batches
from .rollout import RolloutSpec, rollout_common_checks, rollout_nulls, rollout_truth


FIT_SAMPLES = 200
"""Training samples used to fit a baseline's free constant by search. One constant needs no more, and each evaluation is a full rollout."""

FIT_ITERATIONS = 10
"""Golden-section steps, which bracket the constant to 0.7% of its range: the baseline's error is quadratic in it near the minimum."""


def _golden_section(evaluate: Callable[[Tensor], Tensor], low: Tensor, high: Tensor, iterations: int) -> tuple[Tensor, Tensor]:
    ratio = (math.sqrt(5) - 1) / 2
    a, b = low.clone(), high.clone()
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    f_c, f_d = evaluate(c), evaluate(d)
    for _ in range(iterations):
        left = f_c < f_d
        b, a = torch.where(left, d, b), torch.where(left, a, c)
        new_c, new_d = torch.where(left, b - ratio * (b - a), d), torch.where(left, c, a + ratio * (b - a))
        value = evaluate(torch.where(left, new_c, new_d))
        f_c, f_d = torch.where(left, value, f_d), torch.where(left, f_c, value)
        c, d = new_c, new_d
    return torch.where(f_c < f_d, c, d), torch.minimum(f_c, f_d)


def check_stf(samples: Samples, device, batch_size: int, indices: list[int]) -> Report:
    report, params = Report(samples, indices), samples.params
    frames_per_record = int(round(params.record_step / params.dt))

    def build(context, resolution=None, dt=None, **options):
        return stf.FlowSystem(params, resolution, dt=dt, device=device, **options)

    class Monitor:
        def __init__(self, system):
            self.system, self.energy, self.dissipation, self.divergence, self.steps = system, [], [], [], 0

        def __call__(self, state):
            self.energy.append(self.system.energy(state))
            self.dissipation.append(self.system.dissipation(state))
            if self.steps % frames_per_record == 0:
                self.divergence.append(self.system.divergence(state))
            self.steps += 1

        def results(self):
            energy, dissipation = torch.stack(self.energy, dim=1), torch.stack(self.dissipation, dim=1)
            residuals = []
            for start in range(0, energy.shape[1] - 1, frames_per_record):
                stop = start + frames_per_record
                change = energy[:, stop] - energy[:, start]
                residuals.append((change + integrate_samples(dissipation[:, start : stop + 1], self.system.dt)).abs() / change.abs())
            return {"C6b": torch.stack(residuals, dim=1).amax(dim=1), "C6a": torch.stack(self.divergence, dim=1).amax(dim=1)}

    def extra(system, context, states, report, batch):
        newtonian = stf.FlowSystem(dataclasses.replace(params, power_index=1.0), device=device)
        kinematic = params.viscosity_scale * params.mu_zero
        identity = relative_l2(newtonian.tendency(states["end"]), stf.newtonian_tendency(states["end"], newtonian.grid, kinematic))
        report.put("C6c", batch, identity)

    spec = RolloutSpec(
        context=lambda batch, attempts, device: {"generators": [generator(samples.seed, i) for i in batch]},
        build=build, initial=lambda system, context: system.initial(context["generators"]),
        refinements={"dt_halved": {"dt": params.dt / 2}, "grid_doubled": {"resolution": 2 * params.resolution}},
        monitor=Monitor, extra=extra)
    rollout_truth(samples, report, spec, device=device, batch_size=batch_size, indices=indices)
    floor = rollout_common_checks(report, spec.refinements)
    report.check("C6a", "||div u|| / ||grad u||, largest over the recorded frames", threshold=1e-12)
    report.check("C6b", "energy budget d/dt 1/2|u|^2 = -<2 mu D:D> over each record step, relative residual", threshold=1e-6)
    report.check("C6c", "at n = 1 the solver's tendency equals an independent Newtonian Navier-Stokes tendency", threshold=1e-12)

    def flow_model(**options) -> SolverModel:
        system = stf.FlowSystem(params, device=device, **options)
        return SolverModel(lambda static: system, 2)

    fitting = samples.split(samples.train[:FIT_SAMPLES])

    def training_error(scales: Tensor) -> Tensor:
        return torch.stack([protocol.evaluate(flow_model(rheology="newtonian", viscosity_scale=float(s)), samples.task, fitting,
                                              batch_size=2 * batch_size, device=device)["squared_errors"].sum() for s in scales])

    fitted, _ = _golden_section(lambda s: training_error(s.view(-1)).view(s.shape), torch.tensor([0.05 * params.viscosity_scale]),
                                torch.tensor([2.0 * params.viscosity_scale]), FIT_ITERATIONS)
    fitted = float(fitted)
    rollout_nulls(samples, report, mean_symbol=flow_model(rheology="newtonian", viscosity_scale=fitted),
                  solver=lambda resolution: SolverModel(lambda static, system=stf.FlowSystem(params, resolution, device=device): system, 2),
                  device=device, batch_size=batch_size, floor_keys=floor)
    report.nulls["mean_symbol"]["fitted_viscosity"] = fitted * params.mu_zero
    report.nulls["mean_symbol"]["fitted_over_zero_shear"] = fitted / params.viscosity_scale
    report.null("mean_field", flow_model(rheology="mean_field"), batch_size=batch_size, device=device)
    parts = [samples.split([samples.test[p] for p in part]) for part in batches(list(range(len(samples.test))), batch_size)]
    report.null("frozen_viscosity", chunks=[(FrozenViscosity(params, device, samples.task), part) for part in parts], device=device)

    def newtonian(scales: Tensor) -> SolverModel:
        return flow_model(rheology="newtonian", viscosity_scale=scales.to(device), reference=0.5 * params.viscosity_scale * params.mu_zero)

    best = []
    for part in parts:
        count = len(part["trajectories"])

        def per_sample_error(scales: Tensor, part=part, count=count) -> Tensor:
            return protocol.evaluate(newtonian(scales), samples.task, part, batch_size=count, device=device)["squared_errors"]

        best.append(_golden_section(per_sample_error, torch.full((count,), 0.05 * params.viscosity_scale, dtype=torch.float64),
                                    torch.full((count,), 2.0 * params.viscosity_scale, dtype=torch.float64), FIT_ITERATIONS)[0])
    quartiles = torch.quantile(torch.cat(best).double(), torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)).tolist()
    report.null("newtonian_per_sample", chunks=[(newtonian(scales), part) for scales, part in zip(best, parts)], device=device,
                viscosity_quartiles=quartiles)
    return report


class FrozenViscosity:
    def __init__(self, params: stf.ShearThinningFlowParams, device, task: Task) -> None:
        self.params, self.device, self.task, self.calls, self.system = params, device, task, 0, None

    def __call__(self, x: Tensor) -> Tensor:
        if self.calls % self.task.output_steps == 0:
            latest = resize(x[:, 2 * (self.task.input_steps - 1) : 2 * self.task.input_steps].double(), self.params.resolution)
            probe = stf.FlowSystem(self.params, device=self.device)
            mu = probe.viscosity_field(probe.from_fields(latest))
            self.system = stf.FlowSystem(self.params, device=self.device, rheology="frozen", frozen_viscosity=mu)
        self.calls += 1
        return SolverModel(lambda static: self.system, 2)(x)
