from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from ..spectral import resize, truncate


class System:
    resolution: int
    dt: float
    record_step: float
    spin_up: float = 0.0

    @property
    def steps_per_record(self) -> int:
        steps = int(round(self.record_step / self.dt))
        if steps < 1 or abs(steps * self.dt - self.record_step) > 1e-9 * self.record_step:
            raise ValueError(f"record_step={self.record_step} must be a whole multiple of dt={self.dt}.")
        return steps

    @property
    def spin_up_steps(self) -> int:
        steps = int(round(self.spin_up / self.dt))
        if abs(steps * self.dt - self.spin_up) > 1e-9 * max(self.spin_up, 1.0):
            raise ValueError(f"spin_up={self.spin_up} must be a whole multiple of dt={self.dt}.")
        return steps

    def step(self, state):
        raise NotImplementedError

    def fields(self, state) -> Tensor:
        raise NotImplementedError

    def from_fields(self, fields: Tensor):
        raise NotImplementedError

    def advance(self, state, steps: int, monitor: Callable | None = None):
        for _ in range(steps):
            state = self.step(state)
            if monitor is not None:
                monitor(state)
        return state

    def spin(self, state, monitor: Callable | None = None):
        return self.advance(state, self.spin_up_steps, monitor)

    def record(self, state, frames: int, store: int, monitor: Callable | None = None) -> tuple[object, Tensor]:
        recorded = []
        for _ in range(frames):
            state = self.advance(state, self.steps_per_record, monitor)
            recorded.append(truncate(self.fields(state), store))
        return state, torch.stack(recorded, dim=1)


class SolverModel:
    def __init__(self, build: Callable[[Tensor], System], channels: int, input_steps: int = 10) -> None:
        self.build, self.channels, self.input_steps = build, channels, input_steps

    def __call__(self, x: Tensor) -> Tensor:
        width = self.channels * self.input_steps
        latest, static = x[:, width - self.channels : width].double(), x[:, width:].double()
        system = self.build(static)
        state = system.advance(system.from_fields(resize(latest, system.resolution)), system.steps_per_record)
        return resize(system.fields(state), x.shape[-1]).to(x.dtype)


def accepted_draws(n_samples: int, batch_size: int, max_attempts: int,
                   produce: Callable[[list[int], list[int]], tuple[dict[str, Tensor], Tensor]]) -> dict[str, Tensor]:
    """A rejected sample is redrawn from its next attempt's stream, so no sample's draws depend on another's."""
    batches: dict[str, list[Tensor]] = {}
    attempts_used: list[int] = []
    for start in range(0, n_samples, batch_size):
        pending, filled, used = list(range(start, min(start + batch_size, n_samples))), {}, {}
        for attempt in range(max_attempts):
            if not pending:
                break
            arrays, accepted = produce(pending, [attempt] * len(pending))
            for array in arrays.values():
                accepted = accepted & torch.isfinite(array).flatten(1).all(dim=1).to(accepted.device)
            for position, index in enumerate(pending):
                if bool(accepted[position]):
                    filled[index] = {key: array[position] for key, array in arrays.items()}
                    used[index] = attempt + 1
            pending = [index for position, index in enumerate(pending) if not bool(accepted[position])]
        if pending:
            raise RuntimeError(f"Samples {pending} were rejected in all {max_attempts} draws.")
        for index in sorted(filled):
            for key, value in filled[index].items():
                batches.setdefault(key, []).append(value)
            attempts_used.append(used[index])
    arrays = {key: torch.stack(values) for key, values in batches.items()}
    arrays["attempts"] = torch.tensor(attempts_used, dtype=torch.int32)
    return arrays
