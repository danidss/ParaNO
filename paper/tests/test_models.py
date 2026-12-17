"""``load_published`` on a trained cell served as a published one by a fake hub: the cell that trained it is the
reference it must match."""

from __future__ import annotations

import dataclasses
from decimal import Decimal

import pytest
import torch

from parano import load
from parano.pretrained import SEEDS
from paper import records
from paper.models import load_published
from paper.normalization import Normalizers

SEED = SEEDS[0]


def test_published_weights_that_match_their_cell_load_with_their_record(published, synthetic_split):
    cell, folder = published
    loaded = load_published(cell, SEED)
    inputs = synthetic_split(cell.id, "test").inputs
    with torch.no_grad():
        assert torch.equal(loaded.model(inputs), load(folder)(inputs))
    assert loaded.record == records.read(folder / records.RECORD_FILE)


@pytest.mark.parametrize("change, difference", [
    ({"width": 5}, "width is 4, the cell's 5"),
    ({"mode_fraction": 0.5}, "modes"),
    ({"inverse_fft": "packed"}, "inverse_fft"),
    ({"normalizers": Normalizers(input=None, output="channel")}, "has an input normaliser"),
])
def test_published_weights_unlike_their_cell_are_refused(published, change, difference):
    cell, _ = published
    with pytest.raises(ValueError, match=difference):
        load_published(dataclasses.replace(cell, **change), SEED)


@pytest.mark.parametrize("last_digits, accepted", [(0.4, True), (-0.49, True), (0.51, False), (-1, False)])
def test_a_records_learning_rate_matches_its_cell_at_the_digits_tab_a1_prints(published, last_digits, accepted):
    """Offsets in units of the printed rate's last digit."""
    cell, folder = published
    last_digit = 10.0 ** Decimal(repr(cell.recipe.lr)).as_tuple().exponent
    lr = cell.recipe.lr + last_digits * last_digit
    record = records.read(folder / records.RECORD_FILE)
    records.write(dataclasses.replace(record, recipe=dataclasses.replace(record.recipe, lr=lr)),
                  folder / records.RECORD_FILE)
    if accepted:
        assert load_published(cell, SEED).record.recipe.lr == lr
    else:
        with pytest.raises(ValueError, match="lr"):
            load_published(cell, SEED)


def test_a_record_of_another_recipe_is_refused(published):
    cell, _ = published
    with pytest.raises(ValueError, match="batch_size"):
        load_published(dataclasses.replace(cell, recipe=dataclasses.replace(cell.recipe, batch_size=2)), SEED)
