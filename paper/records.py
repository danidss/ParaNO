"""``record.json``: how a published checkpoint was selected and trained, and what its test split scores, each sample
named by its position in the loaded split. It names no run, commit or tracker, so it says only what the weights do."""

from __future__ import annotations

import dataclasses
import json
import os
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from parano import Recipe

RECORD_FILE = "record.json"
PRECISIONS = ("fp32", "tf32")
FIELDS = ("cell", "seed", "selection", "selected_epoch", "recipe", "test", "parameters", "training_precision",
          "scored_on", "history")


@dataclass(frozen=True)
class CheckpointRecord:
    """``test_errors`` holds one error per test sample, in the order of the loaded split. ``history`` holds each
    epoch's training loss, and its validation error where the benchmark has a validation split."""

    cell: str
    seed: int
    selection: str
    selected_epoch: int
    recipe: Recipe
    test_errors: tuple[float, ...]
    parameters: int
    training_precision: str
    scored_on: dict[str, str | None]
    history: tuple[dict[str, float], ...]

    @property
    def test_mean(self) -> float:
        return statistics.fmean(self.test_errors)


def record_for(cell, seed: int, *, selected_epoch: int, recipe: Recipe, errors: Sequence[float], parameters: int,
               training_precision: str, scored_on: dict[str, str | None], train_losses: Sequence[float],
               valid_errors: Sequence[float] | None = None) -> CheckpointRecord:
    """From a run's results rather than the run, so weights trained and scored elsewhere get the same record.
    ``errors`` are in the order of the loaded test split; ``valid_errors`` are given exactly where the cell selects
    on a validation split."""
    check_selection(cell, recipe.epochs, selected_epoch, train_losses, valid_errors)
    if training_precision not in PRECISIONS:
        raise ValueError(f"training_precision is one of {PRECISIONS}; got {training_precision!r}.")
    if not errors:
        raise ValueError("A record needs the test split's errors.")
    history = tuple({"epoch": epoch, "train_loss": float(loss),
                     **({} if valid_errors is None else {"valid_error": float(valid_errors[epoch - 1])})}
                    for epoch, loss in enumerate(train_losses, start=1))
    return CheckpointRecord(cell.id, seed, cell.selection, selected_epoch, recipe, tuple(map(float, errors)),
                            int(parameters), training_precision, dict(scored_on), history)


def check_selection(cell, epochs: int, selected_epoch: int, train_losses: Sequence[float],
                    valid_errors: Sequence[float] | None) -> None:
    """A history of every epoch, and a selected epoch the cell's rule could have chosen."""
    validated = cell.selection == "best_valid"
    if (valid_errors is not None) != validated:
        raise ValueError(f"{cell.id} selects {cell.selection!r}, so validation errors are "
                         f"{'required' if validated else 'not recorded'}.")
    if len(train_losses) != epochs or (validated and len(valid_errors) != epochs):
        raise ValueError(f"The history needs one entry per epoch of the recipe's {epochs}.")
    if not 1 <= selected_epoch <= epochs or (not validated and selected_epoch != epochs):
        raise ValueError(f"{cell.selection!r} cannot select epoch {selected_epoch} of {epochs}.")


def scored_on(device: str | torch.device) -> dict[str, str | None]:
    device = torch.device(device)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    return {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda}


def to_json(record: CheckpointRecord) -> dict[str, Any]:
    return {"cell": record.cell, "seed": record.seed, "selection": record.selection,
            "selected_epoch": record.selected_epoch, "recipe": dataclasses.asdict(record.recipe),
            "test": {"errors": {str(position): error for position, error in enumerate(record.test_errors)},
                     "mean": record.test_mean},
            "parameters": record.parameters, "training_precision": record.training_precision,
            "scored_on": record.scored_on, "history": list(record.history)}


def write(record: CheckpointRecord, path: str | Path) -> Path:
    """Through a temporary file, so a record on disk is always whole: its presence marks a finished run."""
    path = Path(path)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(to_json(record), indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


def read(path: str | Path) -> CheckpointRecord:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if sorted(data) != sorted(FIELDS):
        raise ValueError(f"{path} must hold exactly the fields {sorted(FIELDS)}; found {sorted(data)}.")
    errors = data["test"]["errors"]
    if sorted(errors, key=int) != [str(position) for position in range(len(errors))]:
        raise ValueError(f"{path}'s test errors must be keyed by the positions 0 to {len(errors) - 1}.")
    record = CheckpointRecord(data["cell"], data["seed"], data["selection"], data["selected_epoch"],
                              Recipe(**data["recipe"]), tuple(errors[str(p)] for p in range(len(errors))),
                              data["parameters"], data["training_precision"], data["scored_on"],
                              tuple(data["history"]))
    if record.test_mean != data["test"]["mean"]:
        raise ValueError(f"{path}'s test mean {data['test']['mean']} is not the mean of its errors.")
    return record
