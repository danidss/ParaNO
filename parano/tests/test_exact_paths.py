"""Each faster path against the code it replaced, kept here as the reference: training logs the same numbers and
reaches the same weights, to the bit."""

from __future__ import annotations

import pytest
import torch

import parano.training.loop
from parano import ParaNO, ParaNOConfig, relative_l2


def backward_reading_each_loss(prediction, target):
    """The loss of each backward read on the host at once, a synchronisation per chunk or query."""
    loss = relative_l2(prediction, target).sum()
    loss.backward()
    return loss.detach().item()


def tiny(in_channels, out_channels, **overrides):
    return ParaNO(ParaNOConfig(in_channels=in_channels, out_channels=out_channels, grid=(8, 8), width=4, depth=1,
                               rank=1, linear_rank=1, modes=(4, 3), linear_modes=(2, 2), **overrides))


@pytest.mark.parametrize("kind", ["operator", "rollout", "time_queries"])
def test_summing_losses_on_the_device_logs_the_same_numbers(monkeypatch, kind):
    from parano import OperatorDataset, Recipe, TimeQueryDataset, TrajectoryDataset, fit

    def train():
        torch.manual_seed(0)
        if kind == "operator":
            model, recipe = tiny(2, 1), Recipe(epochs=2, batch_size=3)
            data = OperatorDataset(torch.randn(6, 2, 8, 8), torch.randn(6, 1, 8, 8))
        elif kind == "rollout":
            model = tiny(2, 1)
            data = TrajectoryDataset(torch.randn(6, 4, 1, 8, 8), input_steps=2, output_steps=2)
            recipe = Recipe(epochs=2, batch_size=3, rollout_chunk=3)
        else:
            model = tiny(2, 2, time_steps=3)
            data = TimeQueryDataset(torch.randn(6, 2, 8, 8), torch.randn(6, 6, 8, 8), steps=3)
            recipe = Recipe(epochs=2, batch_size=3, calibrate=False)
        record = fit(model, data, valid=data, recipe=recipe, seed=1, device="cpu")
        history = [(entry.train_loss, entry.valid_error) for entry in record.history]
        return history, [p.detach().clone() for p in model.parameters()]

    history, parameters = train()
    monkeypatch.setattr(parano.training.loop, "_backward", backward_reading_each_loss)
    old_history, old_parameters = train()
    assert history == old_history
    assert all(torch.equal(a, b) for a, b in zip(parameters, old_parameters, strict=True))
