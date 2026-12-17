"""Resume against the uninterrupted run, which is the reference: a resumed run must be indistinguishable from it."""

from __future__ import annotations

import dataclasses
import os

import pytest
import torch
from test_training import KINDS, case, same_weights

from parano import fit
from parano.training.state import load_training_state, save_training_state

KEEP = ("best_valid", 1, "last")


class Interrupted(Exception):
    """A job killed during an epoch, after its last state was saved."""


def interrupt_at(epoch: int):
    def on_epoch(entry, model):
        if entry.epoch == epoch:
            raise Interrupted

    return on_epoch


def trained(history) -> list[tuple]:
    """What training computed, without its measured cost, which no two runs share."""
    return [(entry.epoch, entry.train_loss, entry.valid_error) for entry in history]


def interrupted_run(kind: str, state, *, at: int = 2, **settings):
    model, data, recipe = case(kind)
    with pytest.raises(Interrupted):
        fit(model, data, recipe=recipe, seed=1, device="cpu", on_epoch=interrupt_at(at), save_state_to=state,
            **settings)


@pytest.mark.parametrize("save_state_every, interrupted_epoch, saved_epoch", [(1, 2, 1), (1, 3, 2), (2, 3, 2)])
@pytest.mark.parametrize("kind", KINDS)
def test_a_resumed_run_trains_only_the_epochs_after_its_state_and_equals_an_uninterrupted_one(
        kind, save_state_every, interrupted_epoch, saved_epoch, tmp_path):
    model, data, recipe = case(kind)
    expected = fit(model, data, valid=data, keep=KEEP, recipe=recipe, seed=1, device="cpu")
    state = tmp_path / "run.state"
    interrupted_run(kind, state, at=interrupted_epoch, valid=data, keep=KEEP, save_state_every=save_state_every)
    assert load_training_state(state).completed_epochs == saved_epoch

    resumed, _, _ = case(kind)
    epochs = []
    record = fit(resumed, data, valid=data, keep=KEEP, recipe=recipe, seed=1, device="cpu", save_state_to=state,
                 save_state_every=save_state_every, resume_from=state,
                 on_epoch=lambda entry, trained_model: epochs.append(entry.epoch))
    assert epochs == list(range(saved_epoch + 1, recipe.epochs + 1))
    assert load_training_state(state).completed_epochs == recipe.epochs
    assert same_weights(resumed, model.state_dict())
    assert trained(record.history) == trained(expected.history)
    assert record.kept_epochs == expected.kept_epochs
    for entry in KEEP:
        assert record.weights[entry].keys() == expected.weights[entry].keys()
        assert all(torch.equal(record.weights[entry][name], tensor) for name, tensor in expected.weights[entry].items())


def test_no_state_is_saved_between_the_intervals_epochs(tmp_path):
    state = tmp_path / "run.state"
    interrupted_run("operator", state, at=2, save_state_every=2)
    assert not state.exists()

def test_resuming_with_another_recipe_follows_its_schedule_rather_than_the_saved_one(tmp_path):
    """With no learning rate the weights cannot move, where the saved run's rate would have moved them."""
    state = tmp_path / "run.state"
    interrupted_run("operator", state)
    saved = load_training_state(state).model

    resumed, data, recipe = case("operator")
    fit(resumed, data, recipe=dataclasses.replace(recipe, lr=0.0), seed=1, device="cpu", resume_from=state)
    assert same_weights(resumed, saved)


def test_a_finished_state_trains_nothing_more_and_loads_the_first_kept_weights(tmp_path):
    model, data, recipe = case("operator")
    state = tmp_path / "run.state"
    keep = ("last", "best_valid")
    expected = fit(model, data, valid=data, keep=keep, recipe=recipe, seed=1, device="cpu", save_state_to=state)

    resumed, _, _ = case("operator")
    epochs = []
    record = fit(resumed, data, valid=data, keep=keep, recipe=recipe, seed=1, device="cpu", resume_from=state,
                 on_epoch=lambda entry, trained_model: epochs.append(entry.epoch))
    assert epochs == []
    assert record.kept_epochs == expected.kept_epochs
    assert same_weights(resumed, model.state_dict())


def test_a_write_killed_before_its_rename_leaves_the_previous_state(tmp_path, monkeypatch):
    state = tmp_path / "run.state"
    interrupted_run("operator", state)
    previous = state.read_bytes()

    def killed(source, destination):
        raise Interrupted

    monkeypatch.setattr(os, "replace", killed)
    later = dataclasses.replace(load_training_state(state), completed_epochs=2)
    with pytest.raises(Interrupted):
        save_training_state(later, state)
    assert state.read_bytes() == previous



def test_a_save_interval_below_one_epoch_is_refused_before_training(tmp_path):
    model, data, recipe = case("operator")
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    with pytest.raises(ValueError):
        fit(model, data, recipe=recipe, seed=1, device="cpu", save_state_to=tmp_path / "run.state", save_state_every=0)
    assert same_weights(model, before)


def test_a_state_past_the_recipes_epochs_is_refused(tmp_path):
    model, data, recipe = case("operator")
    state = tmp_path / "run.state"
    fit(model, data, recipe=recipe, seed=1, device="cpu", save_state_to=state)

    resumed, _, _ = case("operator")
    with pytest.raises(ValueError):
        fit(resumed, data, recipe=dataclasses.replace(recipe, epochs=recipe.epochs - 1), seed=1, device="cpu",
            resume_from=state)
