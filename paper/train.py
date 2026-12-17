"""A trained cell is saved in the published layout, ``<out>/<benchmark>/<task>/s<seed>/`` with its ``record.json``,
so it is read and scored as a published one is."""

from __future__ import annotations

import dataclasses
import json
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from torch import nn

from parano import Epoch, Recipe, fit, relative_errors, save
from paper import benchmarks, records
from paper.benchmarks.shape import DataShape
from paper.models import build
from paper.normalization import normalized
from paper.records import RECORD_FILE, CheckpointRecord, record_for, scored_on
from paper.tracking import Untracked, WandbProject

STATE_FILE = "training-state.pt"
RECORDED_PRECISIONS = {"ieee": "fp32", "tf32": "tf32"}


def checkpoint_folder(out: str | Path, cell, seed: int) -> Path:
    return Path(out) / cell.benchmark / cell.task / f"s{seed}"


def train_cell(cell, seed: int, *, out: str | Path, device=None, epochs: int | None = None,
               on_epoch: Callable[[Epoch, nn.Module], None] | None = None, resume: bool = False,
               tracking: WandbProject | None = None) -> CheckpointRecord:
    """``resume`` continues the run saved in the folder, or returns its record once it has finished with this cell,
    seed and recipe, so a requeued job can pass it every time. Without it, a folder that holds a run is refused rather
    than overwritten. A resumed run repeats the epoch its saved state did not reach, so ``on_epoch`` may see that
    epoch twice; the record's history comes from the saved state, which holds each epoch once. The record is written
    last, so a run stopped before it finished never leaves one. ``tracking`` follows the run on wandb from launch until
    its record is logged, and a resumed run continues its wandb run."""
    folder = checkpoint_folder(out, cell, seed)
    record_path, state = folder / RECORD_FILE, folder / STATE_FILE
    recipe = cell.recipe if epochs is None else dataclasses.replace(cell.recipe, epochs=epochs)
    if resume and record_path.exists():
        record = finished_record(record_path, cell, seed, recipe)
        if tracking is not None:
            tracking.close_left_open(record, folder)
        return record
    if not resume and (record_path.exists() or state.exists()):
        raise FileExistsError(f"{folder} already holds a run of {cell.id} s{seed}: resume it, or train into another "
                              "folder.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    precision = training_precision(device)
    folder.mkdir(parents=True, exist_ok=True)
    tracked = Untracked() if tracking is None else tracking.start_run(cell, seed, folder, recipe=recipe, device=device,
                                                                      resume=resume)
    with tracked:
        record = fit_and_record(cell, seed, folder, recipe=recipe, device=device, precision=precision,
                                on_epoch=chained(tracked.log_epoch, on_epoch), resume=resume)
        tracked.log_result(record, folder)
    return record


def fit_and_record(cell, seed: int, folder: Path, *, recipe: Recipe, device: torch.device, precision: str,
                   on_epoch: Callable[[Epoch, nn.Module], None], resume: bool) -> CheckpointRecord:
    record_path, state = folder / RECORD_FILE, folder / STATE_FILE
    train = benchmarks.load(cell.benchmark, cell.task, "train")
    valid = benchmarks.load(cell.benchmark, cell.task, "valid") if cell.selection == "best_valid" else None
    torch.manual_seed(seed)
    model = normalized(build(cell, DataShape.of(train)), cell.normalizers, train)
    run = fit(model, train, valid=valid, recipe=recipe, keep=(cell.selection,), seed=seed, device=device,
              on_epoch=on_epoch, save_state_to=state, resume_from=state if resume and state.exists() else None)
    save(model, folder)
    test = benchmarks.load(cell.benchmark, cell.task, "test")
    errors = relative_errors(model, test, batch_size=recipe.batch_size)
    record = record_for(cell, seed, selected_epoch=run.kept_epochs[cell.selection], recipe=recipe,
                        errors=errors.tolist(), parameters=run.parameters, training_precision=precision,
                        scored_on=scored_on(device), train_losses=[entry.train_loss for entry in run.history],
                        valid_errors=None if valid is None else [entry.valid_error for entry in run.history])
    records.write(record, record_path)
    state.unlink()
    return record


def chained(*callbacks: Callable[[Epoch, nn.Module], None] | None) -> Callable[[Epoch, nn.Module], None]:
    present = [callback for callback in callbacks if callback is not None]

    def on_epoch(entry: Epoch, model: nn.Module) -> None:
        for callback in present:
            callback(entry, model)

    return on_epoch


def finished_record(path: Path, cell, seed: int, recipe: Recipe) -> CheckpointRecord:
    """A finished run answers a resume only for the run asked for, so a different recipe never returns stale
    weights."""
    record = records.read(path)
    if (record.cell, record.seed, record.recipe) != (cell.id, seed, recipe):
        raise ValueError(f"{path} records {record.cell} s{record.seed} trained for {record.recipe.epochs} epochs with "
                         f"{record.recipe}, not {cell.id} s{seed} for {recipe.epochs} epochs with {recipe}; train "
                         "into another folder.")
    return record


def training_precision(device: torch.device) -> str:
    """What fp32 matmuls compute in on the device, as a record states it; a backend left at ``none`` follows the
    global setting."""
    backend = torch.backends.cuda.matmul if device.type == "cuda" else torch.backends.mkldnn.matmul
    chosen = next((p for p in (backend.fp32_precision, torch.backends.fp32_precision) if p != "none"), "ieee")
    if chosen not in RECORDED_PRECISIONS:
        raise ValueError(f"fp32 matmuls on {device.type} run in {chosen}, which no record states; set them to IEEE.")
    return RECORDED_PRECISIONS[chosen]


def progress_printer(cell, seed: int) -> Callable[[Epoch, nn.Module], None]:
    def on_epoch(entry: Epoch, model: nn.Module) -> None:
        print(json.dumps({"cell": cell.id, "seed": seed, "epoch": entry.epoch, "train_loss": entry.train_loss,
                          "valid_error": entry.valid_error}), flush=True)

    return on_epoch


def summary(cell, trained: Sequence[CheckpointRecord]) -> str:
    """In the paper's units, at the epoch the cell selects."""
    means = [1e3 * record.test_mean for record in trained]
    spread = f" +- {statistics.stdev(means):.2f}" if len(means) > 1 else ""
    seeds = " ".join(str(record.seed) for record in trained)
    return (f"{cell.id}: test relative L2 error (x1e-3) {statistics.fmean(means):.2f}{spread}, "
            f"{cell.selection} epoch, seeds {seeds}")
