"""nl6 scores a model by its own protocol, and parano by the protocol its datasets carry: on TheNL6 both must give
the paper's number, to the last bit."""

from __future__ import annotations

import pytest
import torch

import nl6
from parano import OperatorDataset, ParaNO, ParaNOConfig, TrajectoryDataset, evaluate, relative_errors

SAMPLES = 5
GRID = (8, 8)


def tiny_arrays(task: nl6.Task, generator: torch.Generator) -> dict[str, torch.Tensor]:
    def random(*shape):
        return torch.randn(SAMPLES, *shape, *GRID, generator=generator)

    if task.kind == "operator":
        return {"inputs": random(len(task.fields)), "targets": random(len(task.targets))}
    arrays = {"trajectories": random(task.input_steps + task.output_steps, len(task.fields))}
    return arrays | ({"static": random(len(task.static))} if task.static else {})


def parano_dataset(task: nl6.Task, arrays: dict[str, torch.Tensor]):
    if task.kind == "operator":
        return OperatorDataset(arrays["inputs"], arrays["targets"])
    return TrajectoryDataset(arrays["trajectories"], input_steps=task.input_steps, output_steps=task.output_steps,
                             static=arrays.get("static"))


@pytest.mark.parametrize("name", ["dno", "sqg", "vaw"])  # an operator, a rollout, and a rollout with a medium
def test_nl6_and_parano_score_a_model_identically(name):
    task = nl6.task(name)
    generator = torch.Generator().manual_seed(0)
    arrays = tiny_arrays(task, generator)
    torch.manual_seed(0)
    model = ParaNO(ParaNOConfig(in_channels=task.in_channels, out_channels=task.out_channels, grid=GRID, width=4,
                                depth=1, rank=2, linear_rank=2))
    dataset = parano_dataset(task, arrays)
    for batch_size in (2, 16):
        assert torch.equal(nl6.relative_errors(model, task, arrays, batch_size=batch_size),
                           relative_errors(model, dataset, batch_size=batch_size))
        assert nl6.score(model, task, arrays, batch_size=batch_size) == evaluate(model, dataset, batch_size=batch_size)
