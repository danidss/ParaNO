"""Each path through ``train_cell`` at tiny sizes, against the checkpoint it saved, which is the reference: the record
must hold what the saved weights score."""

from __future__ import annotations

import contextlib
import json

import pytest

import paper.models
from parano import Normalized, load, relative_errors
from paper import benchmarks, records
from paper.__main__ import main
from paper.benchmarks.shape import DataShape
from paper.cells import CELLS
from paper.normalization import Normalizers
from paper.reproduce import Options, reproduce
from paper.train import STATE_FILE, checkpoint_folder, summary, train_cell

PATHS = {
    "operator": ("nl6/dno", {}),
    "rollout": ("nl6/ks", {}),
    "time queries": ("geo_pde/plasticity", {}),
    "field normaliser with coordinates": ("geo_pde/darcy", {}),
    "the well": ("the_well/rayleigh_benard", {}),
    "packed": ("nl6/dno", {"inverse_fft": "packed"}),
}


class Killed(Exception):
    """A job stopped after an epoch's callback, before that epoch's state was saved."""


def split(cell, name):
    return benchmarks.load(cell.benchmark, cell.task, name)


@pytest.mark.parametrize("path", PATHS)
def test_a_trained_cell_records_what_its_saved_checkpoint_scores(path, tmp_path, tiny_cell, tiny_models,
                                                                 synthetic_benchmarks, monkeypatch):
    name, overrides = PATHS[path]
    cell = tiny_cell(name, **overrides)
    record = train_cell(cell, 1, out=tmp_path, device="cpu", epochs=1)

    folder = checkpoint_folder(tmp_path, cell, 1)
    assert sorted(file.name for file in folder.iterdir()) == ["config.json", "model.safetensors", records.RECORD_FILE]
    model = load(folder)
    assert isinstance(model, Normalized) == (cell.normalizers != Normalizers(input=None, output=None))
    network = model.model if isinstance(model, Normalized) else model
    assert network.config == paper.models.config_for(cell, DataShape.of(split(cell, "train")))
    rescored = relative_errors(model, split(cell, "test"), batch_size=cell.recipe.batch_size)
    assert record.test_errors == tuple(rescored.tolist())
    assert records.read(folder / records.RECORD_FILE) == record
    assert (record.cell, record.seed, record.selection, record.selected_epoch) == (cell.id, 1, cell.selection, 1)
    assert [("valid_error" in entry) for entry in record.history] == [cell.selection == "best_valid"]
    monkeypatch.setitem(CELLS, cell.id, cell)
    assert reproduce([cell.id], Options(seeds=(1,), checkpoints=tmp_path, device="cpu")) == 0


def test_a_run_killed_after_an_epochs_callback_resumes_to_the_record_of_an_unbroken_run(tmp_path, tiny_cell,
                                                                                         tiny_models,
                                                                                         synthetic_benchmarks):
    cell = tiny_cell("nl6/ks")
    unbroken = train_cell(cell, 1, out=tmp_path / "unbroken", device="cpu", epochs=2)
    seen = []

    def killed_once_at_epoch_2(entry, model):
        seen.append(entry.epoch)
        if seen == [1, 2]:
            raise Killed

    with pytest.raises(Killed):
        train_cell(cell, 1, out=tmp_path / "killed", device="cpu", epochs=2, on_epoch=killed_once_at_epoch_2)
    assert not (checkpoint_folder(tmp_path / "killed", cell, 1) / records.RECORD_FILE).exists()
    resumed = train_cell(cell, 1, out=tmp_path / "killed", device="cpu", epochs=2, on_epoch=killed_once_at_epoch_2,
                         resume=True)
    assert seen == [1, 2, 2]
    assert resumed == unbroken
    assert not (checkpoint_folder(tmp_path / "killed", cell, 1) / STATE_FILE).exists()


def test_resuming_a_finished_run_returns_its_record_and_trains_nothing(tmp_path, tiny_cell, tiny_models,
                                                                     synthetic_benchmarks, monkeypatch):
    cell = tiny_cell("geo_pde/darcy")
    finished = train_cell(cell, 1, out=tmp_path, device="cpu", epochs=1)
    monkeypatch.setattr(benchmarks, "load", lambda *names: pytest.fail("a finished run read its data again"))
    assert train_cell(cell, 1, out=tmp_path, device="cpu", epochs=1, resume=True) == finished


def test_resuming_a_finished_run_with_another_recipe_is_refused(tmp_path, tiny_cell, tiny_models, synthetic_benchmarks):
    cell = tiny_cell("geo_pde/darcy")
    train_cell(cell, 1, out=tmp_path, device="cpu", epochs=1)
    with pytest.raises(ValueError, match="trained for 1 epochs .* for 3 epochs"):
        train_cell(cell, 1, out=tmp_path, device="cpu", epochs=3, resume=True)


@pytest.mark.parametrize("left", ["a finished run", "a killed run"])
def test_a_fresh_run_refuses_a_folder_that_holds_a_run(left, tmp_path, tiny_cell, tiny_models, synthetic_benchmarks):
    cell = tiny_cell("nl6/ks")

    def killed_at_epoch_2(entry, model):
        if entry.epoch == 2:
            raise Killed

    with pytest.raises(Killed) if left == "a killed run" else contextlib.nullcontext():
        train_cell(cell, 1, out=tmp_path, device="cpu", epochs=2,
                   on_epoch=killed_at_epoch_2 if left == "a killed run" else None)
    before = {file.name: file.read_bytes() for file in checkpoint_folder(tmp_path, cell, 1).iterdir()}
    with pytest.raises(FileExistsError, match="resume it"):
        train_cell(cell, 1, out=tmp_path, device="cpu", epochs=2)
    assert {file.name: file.read_bytes() for file in checkpoint_folder(tmp_path, cell, 1).iterdir()} == before


def test_the_train_command_trains_every_seed_it_is_given_and_prints_their_summary(tmp_path, tiny_cell, tiny_models,
                                                                                  synthetic_benchmarks, monkeypatch,
                                                                                  capsys):
    cell = tiny_cell("nl6/dno")
    monkeypatch.setitem(CELLS, cell.id, cell)
    assert main(["train", cell.id, "--seeds", "1", "2", "--epochs", "1", "--out", str(tmp_path), "--device",
                 "cpu"]) == 0
    *epochs, last = capsys.readouterr().out.splitlines()
    assert [(json.loads(line)["seed"], json.loads(line)["epoch"]) for line in epochs] == [(1, 1), (2, 1)]
    trained = [records.read(checkpoint_folder(tmp_path, cell, seed) / records.RECORD_FILE) for seed in (1, 2)]
    assert last == summary(cell, trained)
