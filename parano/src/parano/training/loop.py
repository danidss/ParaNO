from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from parano.budget import count_parameters
from parano.evaluation import evaluate, relative_l2
from parano.protocols import Protocol, TimeQueries
from parano.training.keep import Keep, KeptWeights, resolve_keep
from parano.training.recipe import Recipe
from parano.training.record import Epoch, Record
from parano.training.state import TrainingState, load_training_state, save_training_state
from parano.training.streams import calibration_batch, seed_everything, shuffled_batches


def fit(model: nn.Module, train: Dataset, *, valid: Dataset | None = None, recipe: Recipe = Recipe(),
        keep: Sequence[Keep] | None = None, seed: int = 0, device=None,
        on_epoch: Callable[[Epoch, nn.Module], None] | None = None, save_state_to: str | Path | None = None,
        save_state_every: int = 1, resume_from: str | Path | None = None) -> Record:
    """Takes no test split, so nothing is chosen on one: score the test split once, on the weights ``fit`` leaves
    loaded. ``on_epoch(epoch, model)`` runs on forked random streams, so a logger that draws random numbers leaves
    training as it was. ``seed``, the default 0 included, reseeds every global generator and fixes the batch order, but
    not the initial weights, which the model drew when it was built: seed torch before building it to repeat a run.

    The state at ``save_state_to`` is rewritten every ``save_state_every`` epochs and after the last, so a job
    stopped by its time limit loses at most that many epochs; ``resume_from`` continues it. Resume builds the optimiser
    and its schedule from the recipe passed, so a changed recipe takes effect; with the same recipe the weights equal
    an uninterrupted run's to the bit, on a GPU only with deterministic kernels (``torch.use_deterministic_algorithms``).
    A finished state trains nothing more, so resuming it twice is harmless. ``on_epoch`` runs before an epoch's state
    is saved, so a resumed run calls it again for an epoch rather than skipping one."""
    keep = resolve_keep(keep, has_valid=valid is not None, epochs=recipe.epochs)
    if save_state_every < 1:
        raise ValueError(f"save_state_every counts the epochs between saves, so it is at least 1: {save_state_every}.")
    if recipe.calibrate and isinstance(train.protocol, TimeQueries):
        raise ValueError("Branch calibration needs a time input: train time-query models with Recipe(calibrate=False), "
                         "as the paper's Plasticity was.")
    seed_everything(seed)
    device = _device(device)
    model.to(device)
    batches = shuffled_batches(train, recipe.batch_size, seed)
    kept = KeptWeights(keep, recipe.epochs)
    if resume_from is None:
        optimizer, scheduler, history = _start(model, batches, recipe, device)
    else:
        optimizer, scheduler, history = _resume(load_training_state(resume_from), model, batches, recipe, kept)
    for epoch in range(len(history) + 1, recipe.epochs + 1):
        history.append(_train_and_validate(epoch, model, batches, optimizer, scheduler, recipe, valid, device))
        kept.offer(epoch, model, history[-1].valid_error)
        if on_epoch is not None:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                on_epoch(history[-1], model)
        if save_state_to is not None and (epoch % save_state_every == 0 or epoch == recipe.epochs):
            save_training_state(TrainingState.capture(model, optimizer, history, kept, batches.generator), save_state_to)
    kept.load_first_into(model)
    return Record(parameters=count_parameters(model), keep=keep, kept_epochs=kept.kept_epochs, history=history,
                  weights=kept.weights)


def _start(model: nn.Module, batches: DataLoader, recipe: Recipe, device: torch.device):
    if recipe.calibrate:
        model.calibrate(calibration_batch(batches).to(device))
    optimizer, scheduler = recipe.optimizer(model.parameters(), steps_per_epoch=len(batches))
    return optimizer, scheduler, []


def _resume(state: TrainingState, model: nn.Module, batches: DataLoader, recipe: Recipe, kept: KeptWeights):
    """Skips calibration, whose gains the saved weights already hold."""
    if state.completed_epochs > recipe.epochs:
        raise ValueError(f"The state has completed {state.completed_epochs} epochs, more than the recipe's "
                         f"{recipe.epochs}.")
    optimizer, scheduler = recipe.optimizer(model.parameters(), steps_per_epoch=len(batches),
                                            completed_steps=state.completed_epochs * len(batches))
    state.restore(model, optimizer, kept, batches.generator)
    return optimizer, scheduler, list(state.history)


def train_one_epoch(model: nn.Module, batches: DataLoader, optimizer, scheduler, recipe: Recipe, device) -> float:
    model.train()
    total = 0.0
    for inputs, targets in batches:
        total += _train_batch(model, optimizer, inputs.to(device), targets.to(device), batches.dataset.protocol, recipe)
        scheduler.step()
    return total / len(batches.dataset)


def _train_and_validate(epoch: int, model: nn.Module, batches: DataLoader, optimizer, scheduler, recipe: Recipe,
                        valid: Dataset | None, device: torch.device) -> Epoch:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    train_loss = train_one_epoch(model, batches, optimizer, scheduler, recipe, device)
    seconds = time.perf_counter() - start
    peak_memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    valid_error = None if valid is None else evaluate(model, valid, batch_size=recipe.batch_size)
    return Epoch(epoch, train_loss, valid_error, seconds, peak_memory)


def _device(device) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _backward(prediction: Tensor, target: Tensor) -> Tensor:
    """Returns the loss detached, in float64 on its device, so summing it never waits for the GPU."""
    loss = relative_l2(prediction, target).sum()
    loss.backward()
    return loss.detach().double()


def _train_batch(model, optimizer, inputs: Tensor, targets: Tensor, protocol: Protocol, recipe: Recipe) -> float:
    total = 0.0
    for model_inputs, step_targets in protocol.training_steps(inputs, targets):
        optimizer.zero_grad(set_to_none=True)
        total += sum(_backward(model(*chunk_inputs), chunk_targets)
                     for *chunk_inputs, chunk_targets in _chunks(*model_inputs, step_targets, size=recipe.rollout_chunk))
        optimizer.step()
    return float(total)


def _chunks(*tensors: Tensor, size: int | None):
    """Along the batch, whose per-sample losses add up, so chunks bound memory without changing what is trained."""
    return zip(*(tensor.split(size or len(tensor)) for tensor in tensors))
