"""``fit`` against the training loop of the code before the release, which had no ``keep``, kept here as the
reference, and the contract of ``keep``."""

from __future__ import annotations

import copy
import dataclasses
import random
import re

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from parano import (Normalized, Normalizer, OperatorDataset, ParaNO, ParaNOConfig, Recipe, TimeQueryDataset,
                    TrajectoryDataset, evaluate, fit, relative_l2)
from parano.protocols import Rollout
from parano.training.keep import KeptWeights, resolve_keep
from parano.training.loop import _train_batch

KINDS = ["operator", "rollout", "time_queries"]


def tiny(in_channels, out_channels, **overrides):
    return ParaNO(ParaNOConfig(in_channels=in_channels, out_channels=out_channels, grid=(8, 8), width=4, depth=1,
                               rank=1, linear_rank=1, modes=(4, 3), linear_modes=(2, 2), **overrides))


def case(kind: str):
    """A paper model, its training data and its recipe for each protocol, at tiny sizes."""
    torch.manual_seed(0)
    if kind == "operator":
        model = Normalized(tiny(2, 1), Normalizer.from_data(torch.randn(6, 2, 8, 8)))
        return model, OperatorDataset(torch.randn(6, 2, 8, 8), torch.randn(6, 1, 8, 8)), Recipe(epochs=3, batch_size=3)
    if kind == "rollout":
        data = TrajectoryDataset(torch.randn(6, 4, 1, 8, 8), input_steps=2, output_steps=2)
        return tiny(2, 1), data, Recipe(epochs=3, batch_size=3, rollout_chunk=3)
    data = TimeQueryDataset(torch.randn(6, 2, 8, 8), torch.randn(6, 6, 8, 8), steps=3)
    return tiny(2, 2, time_steps=3), data, Recipe(epochs=3, batch_size=3, calibrate=False)


def fit_before_release(model, train, test, recipe: Recipe, seed: int) -> list[dict]:
    """``fit`` as the code before the release had it, without its checkpointing: it scored a test split after every
    epoch."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    loader = DataLoader(train, batch_size=recipe.batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    if recipe.calibrate:
        model.calibrate(next(iter(loader))[0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=recipe.lr, total_steps=recipe.epochs * len(loader))
    history = []
    for epoch in range(1, recipe.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            total += train_batch_before_release(model, optimizer, x, y, train.protocol, recipe)
            scheduler.step()
        error = evaluate(model, test, batch_size=recipe.batch_size)
        history.append({"epoch": epoch, "train_loss": total / len(train), "test_error": error})
    return history


def backward_before_release(prediction, target):
    loss = relative_l2(prediction, target).sum()
    loss.backward()
    return loss.detach().double()


def train_batch_before_release(model, optimizer, inputs, targets, protocol, recipe: Recipe) -> float:
    total = 0.0
    for model_inputs, step_targets in protocol.training_steps(inputs, targets):
        optimizer.zero_grad(set_to_none=True)
        chunks = chunks_before_release(*model_inputs, step_targets, size=recipe.rollout_chunk)
        total += sum(backward_before_release(model(*chunk_inputs), chunk_targets)
                     for *chunk_inputs, chunk_targets in chunks)
        optimizer.step()
    return float(total)


def chunks_before_release(*tensors, size):
    return zip(*(tensor.split(size or len(tensor)) for tensor in tensors))


def same_weights(model, weights) -> bool:
    state = model.state_dict()
    return list(state) == list(weights) and all(torch.equal(state[name], weights[name]) for name in state)


@pytest.mark.parametrize("validated", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_fit_trains_the_weights_the_loop_before_the_release_trained(kind, validated):
    """Batch orders, the calibration batch and query orders all reach the weights, so they are those of the code
    before the release too."""
    model, data, recipe = case(kind)
    reference = copy.deepcopy(model)
    record = fit(model, data, valid=data if validated else None, keep=("last",), recipe=recipe, seed=1, device="cpu")
    history = fit_before_release(reference, data, data, recipe, seed=1)
    assert same_weights(model, reference.state_dict())
    assert [entry.epoch for entry in record.history] == [entry["epoch"] for entry in history]
    assert [entry.train_loss for entry in record.history] == [entry["train_loss"] for entry in history]
    valid_errors = [entry["test_error"] if validated else None for entry in history]
    assert [entry.valid_error for entry in record.history] == valid_errors


def test_kept_weights_are_those_of_the_epochs_they_name_and_the_first_is_loaded():
    model, data, recipe = case("operator")
    snapshots = {}

    def snapshot(entry, trained):
        snapshots[entry.epoch] = {name: tensor.clone() for name, tensor in trained.state_dict().items()}

    keep = (2, "best_valid", "last")
    record = fit(model, data, valid=data, keep=keep, recipe=recipe, seed=1, device="cpu", on_epoch=snapshot)
    best = min(record.history, key=lambda entry: entry.valid_error).epoch
    assert record.keep == keep and record.kept_epochs == {2: 2, "best_valid": best, "last": recipe.epochs}
    for entry, epoch in record.kept_epochs.items():
        assert all(tensor.device.type == "cpu" for tensor in record.weights[entry].values())
        assert all(torch.equal(record.weights[entry][name], snapshots[epoch][name]) for name in snapshots[epoch])
    assert same_weights(model, record.weights[2]) and not same_weights(model, snapshots[recipe.epochs])


def test_the_earliest_epoch_wins_a_tie_for_best_valid_and_nan_never_wins():
    kept = KeptWeights(("best_valid",), epochs=4)
    for epoch, error in enumerate([0.5, 0.5, float("nan"), 0.7], start=1):
        kept.offer(epoch, torch.nn.Linear(1, 1), error)
    assert kept.kept_epochs == {"best_valid": 1}


@pytest.mark.parametrize("validated", [True, False])
def test_keep_defaults_to_best_valid_with_a_validation_split_and_to_last_without(validated):
    assert resolve_keep(None, has_valid=validated, epochs=3) == (("best_valid",) if validated else ("last",))


@pytest.mark.parametrize("keep, validated", [(("best_valid",), False), (("last", "last"), True), ((0,), True),
                                             ((4,), True), (("best",), True), ((True,), True), ((), True),
                                             ("last", True)])
def test_a_mistaken_keep_fails_before_anything_is_trained(keep, validated):
    model, data, recipe = case("operator")
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError):
        fit(model, data, valid=data if validated else None, keep=keep, recipe=recipe, seed=1, device="cpu")
    assert same_weights(model, before)


def test_calibrating_a_time_query_model_is_refused_before_fit_seeds_anything():
    model, data, recipe = case("time_queries")
    torch.manual_seed(1)
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match=re.escape("Recipe(calibrate=False)")):
        fit(model, data, recipe=dataclasses.replace(recipe, calibrate=True), device="cpu")
    assert torch.equal(torch.get_rng_state(), state)


def test_an_on_epoch_drawing_random_numbers_leaves_training_unchanged():
    """Time queries draw their orders from the global generator, so a draw between epochs would change them."""
    weights = []
    for on_epoch in (None, lambda entry, trained: torch.rand(5)):
        model, data, recipe = case("time_queries")
        fit(model, data, recipe=recipe, seed=1, device="cpu", on_epoch=on_epoch)
        weights.append(model.state_dict())
    assert same_weights(model, weights[0])


@pytest.mark.parametrize("kind", KINDS)
def test_a_loop_of_ones_own_equals_fit_for_one_epoch(kind):
    model, train, recipe = case(kind)
    recipe = dataclasses.replace(recipe, epochs=1, calibrate=False, rollout_chunk=None)
    own = copy.deepcopy(model)
    fit(model, train, recipe=recipe, seed=1, device="cpu")

    torch.manual_seed(1)
    loader = DataLoader(train, batch_size=recipe.batch_size, shuffle=True, generator=torch.Generator().manual_seed(1))
    optimizer, scheduler = recipe.optimizer(own.parameters(), steps_per_epoch=len(loader))
    for epoch in range(recipe.epochs):
        for inputs, targets in loader:
            for model_inputs, step_targets in train.protocol.training_steps(inputs, targets):
                relative_l2(own(*model_inputs), step_targets).sum().backward()
                optimizer.step()
                optimizer.zero_grad()
            scheduler.step()
    assert same_weights(model, own.state_dict())


def test_rollout_feeds_predictions_back():
    x = torch.tensor([0.0, 1.0]).view(1, 2, 1, 1)
    rollout = Rollout(input_steps=2, output_steps=3, state_channels=1)
    assert rollout.predict(lambda window: window[:, 1:] + 1, x).flatten().tolist() == [2, 3, 4]


def test_an_exact_models_rollout_equals_teacher_forcing():
    """A model that steps the data exactly feeds itself the true frames, so its rollout sees the windows teacher forcing
    trains on."""

    def step(window):  # a linear recurrence of two frames, forced by a static field
        return 0.5 * window[:, 1:2] - 0.25 * window[:, 0:1] + window[:, 2:3]

    torch.manual_seed(0)
    frames = [torch.randn(3, 1, 8, 8, dtype=torch.float64) for _ in range(2)]
    static = torch.randn(3, 1, 8, 8, dtype=torch.float64)
    for _ in range(3):
        frames.append(step(torch.cat([frames[-2], frames[-1], static], dim=1)))
    inputs, targets = torch.cat([*frames[:2], static], dim=1), torch.stack(frames[2:], dim=1)
    rollout = Rollout(input_steps=2, output_steps=3, state_channels=1)
    [((windows,), step_targets)] = rollout.training_steps(inputs, targets)
    assert torch.equal(rollout.predict(step, inputs), targets) and torch.equal(step(windows), step_targets)


def test_chunked_rollout_training_has_the_same_gradient():
    model = tiny(2, 1).double()
    dataset = TrajectoryDataset(torch.randn(2, 5, 1, 8, 8), input_steps=2, output_steps=3)
    x, y = (tensor.double() for tensor in dataset[:])
    gradients = []
    for chunk in (None, 2):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        _train_batch(model, optimizer, x, y, dataset.protocol, Recipe(rollout_chunk=chunk))
        gradients.append([p.grad.clone() for p in model.parameters()])
    for unchunked, chunked in zip(*gradients):
        torch.testing.assert_close(unchunked, chunked)



def optimizer_settings(optimizer) -> dict:
    return {key: value for key, value in optimizer.param_groups[0].items() if key != "params"}


@pytest.mark.parametrize("completed_steps", [0, 1, 4, 9])
def test_a_schedule_after_completed_steps_follows_one_cycle_from_that_step(completed_steps):
    recipe, steps_per_epoch = Recipe(epochs=3), 3
    total = recipe.epochs * steps_per_epoch
    reference_optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=recipe.lr,
                                            weight_decay=recipe.weight_decay)
    reference = torch.optim.lr_scheduler.OneCycleLR(reference_optimizer, max_lr=recipe.lr, total_steps=total)
    for _ in range(completed_steps):
        reference_optimizer.step()
        reference.step()

    optimizer, scheduler = recipe.optimizer([torch.nn.Parameter(torch.zeros(1))], steps_per_epoch,
                                            completed_steps=completed_steps)
    for _ in range(completed_steps, total):
        assert optimizer_settings(optimizer) == optimizer_settings(reference_optimizer)
        for stepped_optimizer, stepped_scheduler in ((optimizer, scheduler), (reference_optimizer, reference)):
            stepped_optimizer.step()
            stepped_scheduler.step()
    assert optimizer_settings(optimizer) == optimizer_settings(reference_optimizer)
