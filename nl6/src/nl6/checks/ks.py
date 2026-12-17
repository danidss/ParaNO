from __future__ import annotations

import math
from collections.abc import Callable

import torch

from ..generators import ks
from ..generators.systems import SolverModel
from ..spectral import generator
from .report import Report, Samples
from .rollout import RolloutSpec, rollout_common_checks, rollout_nulls, rollout_truth


def check_ks(samples: Samples, device, batch_size: int, indices: list[int]) -> Report:
    report, params = Report(samples, indices), samples.params
    systems: dict = {}

    def build(context, resolution=None, dt=None, **options):
        return ks.KuramotoSivashinskySystem(params, resolution, dt=dt, device=device, **options)

    def extra(system, context, states, report, batch):
        report.put("C6d", batch, system.imaginary)
        frames = states["frames"]
        report.put("C6c", batch, frames.mean(dim=(-2, -1)).abs().flatten(1).amax(dim=1))
        _, following = system.record(states["end"], params.frames, params.store_resolution)
        report.put("stationarity_window", batch, frames.pow(2).mean(dim=(1, 2, 3, 4)))
        report.put("stationarity_next", batch, following.pow(2).mean(dim=(1, 2, 3, 4)))

    spec = RolloutSpec(
        context=lambda batch, attempts, device: {"generators": [generator(samples.seed, i, a - 1) for i, a in zip(batch, attempts)]},
        build=lambda context, **options: build(context, **({"track_imaginary": True} if not options else {}), **options),
        initial=lambda system, context: system.initial(context["generators"]),
        refinements={"dt_halved": {"dt": params.dt / 2}, "grid_doubled": {"resolution": 2 * params.resolution}}, extra=extra)
    rollout_truth(samples, report, spec, device=device, batch_size=batch_size, indices=indices)
    floor = rollout_common_checks(report, spec.refinements)
    report.check("C6c", "stored mean mode, largest absolute value over frames (float64 projection)", threshold=1e-12)
    report.check("C6d", "imaginary part of the field before re-imposition, relative, largest over all steps", threshold=1e-12)
    window, following = report.column("stationarity_window", indices), report.column("stationarity_next", indices)
    report.check("C6b", "stationarity: population median of <u^2> over frames 1-20 against the next 20 frames",
                 value=abs(float(window.median()) / float(following.median()) - 1.0), threshold=0.05)
    report.check("C6a", "growth rate of single modes against |k|^2 - |k|^4, relative", value=linear_growth_error(params, device),
                 threshold=1e-6)

    def cached(resolution: int, **options) -> Callable:
        key = (resolution, tuple(sorted(options.items())))
        if key not in systems:
            systems[key] = ks.KuramotoSivashinskySystem(params, resolution, device=device, **options)
        return lambda static: systems[key]

    rollout_nulls(samples, report, mean_symbol=SolverModel(cached(params.resolution, nonlinear=False), 1),
                  solver=lambda resolution: SolverModel(cached(resolution), 1), device=device, batch_size=batch_size, floor_keys=floor)
    return report


def linear_growth_error(params: ks.KuramotoSivashinskyParams, device, duration: float = 1.0, amplitude: float = 1e-12) -> float:
    """Run through the full non-linear stepper, so the check covers the solver the data came from."""
    system = ks.KuramotoSivashinskySystem(params, device=device)
    grid = system.grid
    modes = [(m, n) for m, n in ((1, 0), (3, 0), (0, 6), (4, 4), (10, 0), (7, 9)) if max(m, n) < system.resolution // 3]
    x = torch.arange(system.resolution, dtype=torch.float64, device=grid.k_abs.device) * params.length / system.resolution
    fields = torch.stack([amplitude * torch.cos(2 * math.pi / params.length * (m * x.view(-1, 1) + n * x.view(1, -1))) for m, n in modes])
    state = system.advance(system.from_fields(fields.unsqueeze(1)), int(round(duration / params.dt)))
    worst = 0.0
    for sample, (m, n) in enumerate(modes):
        k_squared = (2 * math.pi / params.length) ** 2 * (m * m + n * n)
        expected = k_squared - k_squared**2
        measured = math.log(float(state[sample, m, n].abs()) / float(system.from_fields(fields.unsqueeze(1))[sample, m, n].abs())) / duration
        worst = max(worst, abs(measured - expected) / max(abs(expected), 1e-3))
    return worst
