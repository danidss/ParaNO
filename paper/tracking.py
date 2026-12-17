"""``paper train --wandb``: each seed's run followed on wandb from launch until its record is logged. wandb is in the
repository's dev group and in no package, so it is imported only for a tracked run. wandb's console capture is the
run's output log."""

from __future__ import annotations

import dataclasses
import importlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from parano import Epoch, Recipe
from parano.checkpoint import CONFIG_FILE, WEIGHTS_FILE
from paper.records import RECORD_FILE, CheckpointRecord, scored_on

RUN_ID_FILE = "wandb-run-id"
MODEL_FILES = (CONFIG_FILE, WEIGHTS_FILE, RECORD_FILE)


@dataclass(frozen=True)
class WandbProject:
    """Without an entity, wandb logs to its default one."""

    name: str
    entity: str | None = None

    def start_run(self, cell, seed: int, folder: Path, *, recipe: Recipe, device: torch.device,
                  resume: bool) -> TrackedRun:
        """One wandb run per seed, grouped by cell. Its id stays in the run's folder until the run has logged its
        record, so a resumed job continues the same wandb run."""
        id_file = folder / RUN_ID_FILE
        return self._open(id_file, id=id_file.read_text().strip() if resume and id_file.exists() else None,
                          group=cell.id, name=f"{cell.id}/s{seed}", config=run_config(cell, seed, recipe, device))

    def close_left_open(self, record: CheckpointRecord, folder: Path) -> None:
        """A job stopped after writing its record, but before its wandb run had logged it, leaves the run's id behind:
        the next resume logs the record to that run."""
        id_file = folder / RUN_ID_FILE
        if id_file.exists():
            with self._open(id_file, id=id_file.read_text().strip()) as run:
                run.log_result(record, folder)

    def _open(self, id_file: Path, **fields) -> TrackedRun:
        wandb = import_wandb()
        run = wandb.init(project=self.name, entity=self.entity, resume="allow", **fields)
        id_file.write_text(run.id)
        return TrackedRun(wandb, run, id_file)


class TrackedRun:
    """Each epoch is logged at its number as wandb's step. A resumed job repeats the epoch its saved state had not
    reached, and a resumed wandb run starts one step past the last it logged, so an epoch below that step is already
    logged."""

    def __init__(self, wandb, run, id_file: Path) -> None:
        self.wandb, self.run, self.id_file = wandb, run, id_file
        self.first_unlogged_epoch = run.starting_step

    def log_epoch(self, entry: Epoch, model: nn.Module) -> None:
        if entry.epoch >= self.first_unlogged_epoch:
            values = {name: value for name, value in dataclasses.asdict(entry).items() if value is not None}
            self.run.log(values, step=entry.epoch, commit=True)

    def log_result(self, record: CheckpointRecord, folder: Path) -> None:
        """The test errors as the record holds them, each sample named by its position in the test split, and the
        saved folder as the run's model."""
        self.run.summary.update({"selected_epoch": record.selected_epoch, "test/mean_error": record.test_mean,
                                 "parameters": record.parameters})
        errors = self.wandb.Table(columns=["position", "error"],
                                  data=[[position, error] for position, error in enumerate(record.test_errors)])
        self.run.log({"test/errors": errors})
        model = self.wandb.Artifact(f"{record.cell.replace('/', '-')}-s{record.seed}", type="model")
        for name in MODEL_FILES:
            model.add_file(str(folder / name))
        self.run.log_artifact(model)

    def __enter__(self) -> TrackedRun:
        return self

    def __exit__(self, kind, error, traceback) -> None:
        """A run that failed keeps its id, so resuming the job continues it."""
        self.run.finish(exit_code=0 if kind is None else 1)
        if kind is None:
            self.id_file.unlink()


class Untracked:
    """A run with no tracking, so ``train_cell`` reads the same either way."""

    def log_epoch(self, entry: Epoch, model: nn.Module) -> None:
        pass

    def log_result(self, record: CheckpointRecord, folder: Path) -> None:
        pass

    def __enter__(self) -> Untracked:
        return self

    def __exit__(self, kind, error, traceback) -> None:
        pass


def run_config(cell, seed: int, recipe: Recipe, device: torch.device) -> dict:
    """The cell with the recipe it was trained with, which ``--epochs`` may have shortened."""
    return {**dataclasses.asdict(dataclasses.replace(cell, recipe=recipe)), "cell": cell.id,
            "selection": cell.selection, "seed": seed, "commit": checkout_commit(), "device": str(device),
            **scored_on(device)}


def checkout_commit() -> str | None:
    """None outside a git checkout, where no commit names the code."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
                              text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return head.stdout.strip()


def import_wandb():
    try:
        return importlib.import_module("wandb")
    except ImportError as error:
        raise ImportError("paper train --wandb logs through wandb, which is in this repository's `dev` dependency "
                          "group: add that group to how you sync this environment.") from error
