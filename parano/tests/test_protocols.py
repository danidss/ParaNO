"""Training steps, predictions and normalisers against ``data_before_protocols.py``, the code that ran them before
datasets carried their protocols. Only data moves, so every comparison is to the bit, in float64 where the data allows
it."""

from __future__ import annotations

import pytest
import torch

import data_before_protocols as before
from parano import (Normalized, OperatorDataset, ParaNO, ParaNOConfig, Recipe, TimeQueryDataset,
                    TrajectoryDataset, predict)
from parano.protocols import Operator, Rollout, TimeQueries
from parano.training.loop import _train_batch


def tiny(in_channels, out_channels, **overrides):
    return ParaNO(ParaNOConfig(in_channels=in_channels, out_channels=out_channels, grid=(8, 8), width=4, depth=1,
                               rank=1, linear_rank=1, modes=(4, 3), linear_modes=(2, 2), **overrides))


def case(kind: str):
    """A model, a batch, its protocol and the task that stood for it before, at tiny sizes."""
    torch.manual_seed(0)
    if kind == "operator":
        return tiny(2, 1), torch.randn(3, 2, 8, 8), torch.randn(3, 1, 8, 8), Operator(), before.Task()
    if kind == "rollout":
        protocol, task = Rollout(2, 2, state_channels=2), before.Task.rollout(input_steps=2, output_steps=2, state_channels=2)
        return tiny(5, 2), torch.randn(3, 5, 8, 8), torch.randn(3, 2, 2, 8, 8), protocol, task
    protocol, task = TimeQueries(steps=3, fields=2), before.Task.time_queries(steps=3, fields=2)
    return tiny(2, 2, time_steps=3), torch.randn(3, 2, 8, 8), torch.randn(3, 6, 8, 8), protocol, task


@pytest.mark.parametrize("kind, chunk", [("operator", None), ("rollout", None), ("rollout", 3), ("time_queries", None)])
def test_a_training_batch_is_the_one_before(kind, chunk):
    model, x, y, protocol, task = case(kind)
    model, x, y = model.double(), x.double(), y.double()
    old = ParaNO(model.config).double()
    old.load_state_dict(model.state_dict())
    losses = []
    for trained, train_batch in ((model, lambda m, o: _train_batch(m, o, x, y, protocol, Recipe(rollout_chunk=chunk))),
                                 (old, lambda m, o: before.train_batch(m, o, x, y, task, chunk))):
        torch.manual_seed(1)
        losses.append(train_batch(trained, torch.optim.AdamW(trained.parameters(), lr=1e-2)))
    assert losses[0] == losses[1]
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), old.parameters(), strict=True))


@pytest.mark.parametrize("kind", ["operator", "rollout", "time_queries"])
def test_a_prediction_is_the_one_before(kind):
    model, x, _, protocol, task = case(kind)
    model, x = model.double().eval(), x.double()
    expected = before.rollout(model, x, task) if kind == "rollout" else model(x)
    assert torch.equal(protocol.predict(model, x), expected)


def datasets(kind: str):
    """The same samples as a dataset now and before, with the task that stood for its protocol."""
    torch.manual_seed(0)
    if kind == "rollout":
        trajectories, static = torch.randn(5, 4, 2, 8, 8), torch.randn(5, 1, 8, 8)
        return (TrajectoryDataset(trajectories, input_steps=2, output_steps=2, static=static),
                before.TrajectoryDataset(trajectories, input_steps=2, output_steps=2, static=static),
                before.Task.rollout(input_steps=2, output_steps=2, state_channels=2))
    inputs, targets = torch.randn(5, 2, 8, 8), torch.randn(5, 6, 8, 8)
    if kind == "time_queries":
        return TimeQueryDataset(inputs, targets, steps=3), OperatorDataset(inputs, targets), before.Task()
    return OperatorDataset(inputs, targets), OperatorDataset(inputs, targets), before.Task()


@pytest.mark.parametrize("kind", ["operator", "rollout", "time_queries"])
def test_samples_and_predictions_over_a_dataset_are_the_ones_before(kind):
    dataset, old, task = datasets(kind)
    for index in range(len(dataset)):
        assert all(torch.equal(a, b) for a, b in zip(dataset[index], old[index], strict=True))
    model = tiny(5, 2) if kind == "rollout" else tiny(2, 2, time_steps=3) if kind == "time_queries" else tiny(2, 6)
    assert torch.equal(predict(model, dataset, batch_size=2), before.predict(model, old, task, batch_size=2))


@pytest.mark.parametrize("kind", ["operator", "rollout"])
def test_normalizers_from_training_data_are_the_ones_the_scripts_fitted(kind):
    dataset, old, _ = datasets(kind)
    inputs = torch.stack([old[index][0] for index in range(len(old))]) if kind == "rollout" else old.inputs
    model = Normalized.from_training_data(torch.nn.Identity(), dataset)
    for normalizer, data in ((model.input, inputs), (model.output, old.targets)):
        mean, std = before.channel_statistics(data)
        assert torch.equal(normalizer.mean, mean.float()) and torch.equal(normalizer.std, std.float().clamp_min(1e-7))
