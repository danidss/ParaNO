from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..generators.systems import SolverModel, System
from ..spectral import energy_fraction_above, octave_fractions, relative_l2, resize, truncate
from ..tasks import Task
from .report import Report, Samples, band_cutoff, batches


class Persistence:
    def __init__(self, task: Task) -> None:
        self.channels, self.steps = len(task.fields), task.input_steps

    def __call__(self, x: Tensor) -> Tensor:
        return x[:, (self.steps - 1) * self.channels : self.steps * self.channels]


@dataclass
class RolloutSpec:
    context: Callable
    build: Callable
    initial: Callable
    refinements: dict[str, dict]
    monitor: Callable | None = None
    extra: Callable | None = None


def rollout_truth(samples: Samples, report: Report, spec: RolloutSpec, *, device, batch_size: int, indices: list[int]) -> None:
    store, frames = samples.params.store_resolution, samples.task.frames
    half = frames // 2
    stored = samples.arrays["trajectories"]
    for batch_number, batch in enumerate(batches(indices, batch_size)):
        context = spec.context(batch, samples.attempts[batch].tolist(), device)
        base = spec.build(context)
        start = base.spin(spec.initial(base, context))
        monitor = spec.monitor(base) if spec.monitor else None
        if monitor is not None:
            monitor(start)
        state_half, first = base.record(start, half, store, monitor)
        state_end, second = base.record(state_half, frames - half, store, monitor)
        solved = torch.cat([first, second], dim=1)
        report.put("reproduction", batch, relative_l2(solved.float().double(), stored[batch].to(device).double()))
        for name, options in spec.refinements.items():
            refined = spec.build(context, **options)
            state = refined.from_fields(resize(base.fields(start), refined.resolution))
            report.put(f"C1_{name}", batch, relative_l2(refined.record(state, frames, store)[1], solved))
        lifted = base.from_fields(resize(truncate(base.fields(state_half), store), base.resolution))
        report.put("C2", batch, relative_l2(base.record(lifted, frames - half, store)[1], second))
        report.put("headroom", batch, energy_fraction_above(solved, band_cutoff(store)))
        if monitor is not None:
            for key, values in monitor.results().items():
                report.put(key, batch, values)
        if spec.extra is not None:
            spec.extra(base, context, {"start": start, "half": state_half, "end": state_end, "frames": solved}, report, batch)
        if batch_number == 0:
            report.diagnostics["twin_growth"] = twin_growth(base, start, frames, store)
            report.diagnostics["octave_fractions_frame_1"] = octave_fractions(solved[:, 0]).mean(dim=0).tolist()
            report.diagnostics[f"octave_fractions_frame_{half}"] = octave_fractions(solved[:, half - 1]).mean(dim=0).tolist()
            report.diagnostics[f"octave_fractions_frame_{frames}"] = octave_fractions(solved[:, -1]).mean(dim=0).tolist()


def twin_growth(system: System, start, frames: int, store: int, epsilon: float = 1e-6) -> dict:
    """The e-folding time is fitted while the divergence is below 1e-2, where growth is still linear."""
    fields = system.fields(start)
    noise = torch.randn(fields.shape, generator=torch.Generator().manual_seed(12345), dtype=torch.float64).to(fields.device)
    noise = truncate(noise, store)
    noise = resize(noise, system.resolution)
    scale = epsilon * torch.linalg.vector_norm(fields.flatten(1), dim=1) / torch.linalg.vector_norm(noise.flatten(1), dim=1)
    twin = system.from_fields(fields + noise * scale.view(-1, 1, 1, 1))
    _, reference = system.record(start, frames, store)
    _, perturbed = system.record(twin, frames, store)
    divergence = torch.stack([relative_l2(perturbed[:, f], reference[:, f]).mean() for f in range(frames)]).cpu().numpy()
    times = np.arange(1, frames + 1) * system.record_step
    usable = (divergence > 0) & (divergence < 1e-2)
    efold = None
    if usable.sum() >= 4:
        rate = np.polyfit(times[usable], np.log(divergence[usable]), 1)[0]
        efold = float(1 / rate) if rate > 0 else None
    return {"divergence": divergence.tolist(), "efold_time": efold}


def rollout_nulls(samples: Samples, report: Report, *, mean_symbol, solver: Callable[[int], SolverModel], device,
                  batch_size: int, floor_keys: list[str]) -> None:
    task, store = samples.task, samples.params.store_resolution
    trivial = report.null("trivial", Persistence(task), keep=True, batch_size=batch_size, device=device)
    symbol = report.null("mean_symbol", mean_symbol, keep=True, batch_size=batch_size, device=device)
    for resolution in (store, store // 2):
        report.null(f"solver_{resolution}", solver(resolution), batch_size=batch_size, device=device, resolution=resolution)
    floor = max(report.checks[key]["value"] for key in floor_keys)
    report.check("C4", "distance of the target to the fitted mean-symbol baseline, test mean, against 10x the data floor",
                 value=symbol["score"], threshold=10 * floor, relation=">=")
    report.checks["C2"]["threshold"] = 0.1 * symbol["score"]
    report.checks["C2"]["passed"] = bool(report.checks["C2"]["value"] <= 0.1 * symbol["score"]) and not report.checks["C2"]["nonfinite"]
    report.check("C5", "persistence baseline over the target, test median", value=trivial["median"], threshold=0.2, relation=">=")
    frames = samples.arrays["trajectories"].double()
    liveness = frames[:, -1].pow(2).flatten(1).sum(dim=1) / frames[:, 0].pow(2).flatten(1).sum(dim=1)
    report.check("liveness", "energy at the last frame over the first, median", values=liveness, statistic="median", threshold=0.1, relation=">=")


def rollout_common_checks(report: Report, refinements: dict[str, dict]) -> list[str]:
    for name in refinements:
        report.check(f"C1_{name}", f"refinement, {name.replace('_', ' ')}, over all frames from the first recorded state", threshold=1e-4)
    report.check("C2", "closure over the target: stored state lifted and advanced against the fine solve", threshold=None)
    report.check("headroom", "energy above 2/3 of the stored Nyquist (reported)")
    report.check("reproduction", "relative L2 between the stored frames and a fresh solve (reported)")
    return [f"C1_{name}" for name in refinements] + ["C2"]
