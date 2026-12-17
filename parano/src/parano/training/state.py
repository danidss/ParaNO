"""A run's state between epochs, kept apart from model checkpoints: it exists to continue training, not to ship
weights."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from parano.training.keep import Keep, KeptWeights
from parano.training.record import Epoch
from parano.training.streams import capture_random_states, restore_random_states


@dataclass
class TrainingState:
    """Holds no optimiser settings and no schedule: resume builds both from the recipe passed, so that recipe is the
    one that trains, and positions the schedule after ``completed_epochs``."""

    completed_epochs: int
    model: dict[str, Tensor]
    optimizer: dict[int, dict[str, Tensor]]
    history: list[Epoch]
    kept_weights: dict[Keep, dict[str, Tensor]]
    kept_epochs: dict[Keep, int]
    best_valid_error: float
    random_states: dict

    @classmethod
    def capture(cls, model: nn.Module, optimizer: Optimizer, history: list[Epoch], kept: KeptWeights,
                shuffling: torch.Generator) -> TrainingState:
        return cls(completed_epochs=len(history), model=model.state_dict(), optimizer=optimizer.state_dict()["state"],
                   history=list(history), kept_weights=dict(kept.weights), kept_epochs=dict(kept.kept_epochs),
                   best_valid_error=kept.best_valid_error, random_states=capture_random_states(shuffling))

    def restore(self, model: nn.Module, optimizer: Optimizer, kept: KeptWeights, shuffling: torch.Generator) -> None:
        """Only the per-parameter state reaches the optimiser. Loading its whole saved state would bring back the
        saved run's learning rate, betas and schedule bounds over those of the recipe passed."""
        model.load_state_dict(self.model)
        optimizer.load_state_dict({"state": self.optimizer, "param_groups": optimizer.state_dict()["param_groups"]})
        kept.restore(self.kept_weights, self.kept_epochs, self.best_valid_error)
        restore_random_states(self.random_states, shuffling)


def save_training_state(state: TrainingState, path: str | Path) -> None:
    """Through a temporary file, on disk before it replaces the previous state, so a job killed mid-write leaves that
    state whole."""
    path = Path(path)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("wb") as file:
        torch.save({**vars(state), "history": [dataclasses.asdict(entry) for entry in state.history]}, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def load_training_state(path: str | Path) -> TrainingState:
    """``weights_only=True`` unpickles no code, so a state file is as safe to load as a tensor."""
    fields = torch.load(path, map_location="cpu", weights_only=True)
    return TrainingState(**{**fields, "history": [Epoch(**entry) for entry in fields["history"]]})
