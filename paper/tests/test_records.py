from __future__ import annotations

import dataclasses
import json
import statistics

import pytest
import torch

from paper import records
from paper.cells import cell

EPOCHS = 3
CELLS = {"best_valid": "nl6/sqg", "last": "geo_pde/darcy"}


def results(selection: str, **overrides) -> dict:
    """What a run elsewhere hands over, without the run: its errors, its history and how it trained."""
    generator = torch.Generator().manual_seed(0)
    losses = torch.rand(EPOCHS, generator=generator, dtype=torch.float64).tolist()
    valid = torch.rand(EPOCHS, generator=generator, dtype=torch.float64).tolist()
    fields = {"selected_epoch": 1 + valid.index(min(valid)) if selection == "best_valid" else EPOCHS,
              "recipe": dataclasses.replace(cell(CELLS[selection]).recipe, epochs=EPOCHS),
              "errors": torch.rand(5, generator=generator, dtype=torch.float64).tolist(), "parameters": 123,
              "training_precision": "fp32", "scored_on": records.scored_on("cpu"), "train_losses": losses,
              "valid_errors": valid if selection == "best_valid" else None}
    return {**fields, **overrides}


@pytest.mark.parametrize("selection", CELLS)
def test_a_record_made_from_a_runs_results_writes_the_schema_and_reads_back(selection, tmp_path):
    given = results(selection)
    record = records.record_for(cell(CELLS[selection]), 2, **given)
    path = records.write(record, tmp_path / records.RECORD_FILE)
    stored = json.loads(path.read_text())
    assert sorted(stored) == sorted(records.FIELDS)
    assert (stored["cell"], stored["seed"], stored["selection"]) == (CELLS[selection], 2, selection)
    assert stored["test"]["errors"] == {str(position): error for position, error in enumerate(given["errors"])}
    assert stored["test"]["mean"] == statistics.fmean(given["errors"])
    assert stored["recipe"] == dataclasses.asdict(given["recipe"])
    assert [entry["train_loss"] for entry in stored["history"]] == given["train_losses"]
    assert [entry.get("valid_error") for entry in stored["history"]] == (given["valid_errors"] or [None] * EPOCHS)
    assert records.read(path) == record


@pytest.mark.parametrize("selection, overrides, message", [
    ("last", {"valid_errors": [0.1] * EPOCHS}, "not recorded"),
    ("best_valid", {"valid_errors": None}, "required"),
    ("last", {"train_losses": [0.1] * (EPOCHS - 1)}, "one entry per epoch"),
    ("last", {"selected_epoch": EPOCHS - 1}, "cannot select"),
    ("best_valid", {"selected_epoch": EPOCHS + 1}, "cannot select"),
    ("last", {"training_precision": "bf16"}, "training_precision"),
    ("last", {"errors": []}, "errors"),
])
def test_a_record_inconsistent_with_its_cell_or_recipe_is_refused(selection, overrides, message):
    with pytest.raises(ValueError, match=message):
        records.record_for(cell(CELLS[selection]), 2, **results(selection, **overrides))


@pytest.mark.parametrize("change, message", [
    (lambda stored: stored.update(run="name"), "exactly the fields"),
    (lambda stored: stored["test"]["errors"].pop("0"), "keyed by the positions"),
    (lambda stored: stored["test"].update(mean=stored["test"]["mean"] * 2), "not the mean"),
])
def test_a_record_file_changed_by_hand_is_refused(change, message, tmp_path):
    path = records.write(records.record_for(cell(CELLS["last"]), 2, **results("last")), tmp_path / "record.json")
    stored = json.loads(path.read_text())
    change(stored)
    path.write_text(json.dumps(stored))
    with pytest.raises(ValueError, match=message):
        records.read(path)
