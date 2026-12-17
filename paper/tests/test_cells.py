from __future__ import annotations

import pytest
import torch

from parano import PRETRAINED, ParaNOConfig, fraction_of_modes
from parano.pretrained import SEEDS
from paper import benchmarks, listing
from paper.cells import CELLS, ITEMS, cell, cells_of
from paper.models import build


@pytest.mark.parametrize("name", CELLS)
def test_every_cell_builds_at_its_real_width_on_meta(name):
    built = CELLS[name]
    shape = benchmarks.shape(built.benchmark, built.task)
    with torch.device("meta"):
        model = build(built, shape)
    assert model.config == ParaNOConfig(
        in_channels=shape.in_channels, out_channels=shape.out_channels, grid=shape.grid, width=built.width,
        modes=fraction_of_modes(shape.grid, built.mode_fraction), time_steps=shape.time_steps,
        grid_coordinates=built.grid_coordinates, inverse_fft=built.inverse_fft)
    assert built.seeds == SEEDS


def test_the_published_names_of_the_harness_benchmarks_are_its_cells():
    assert {name for name in PRETRAINED if name.split("/")[0] in benchmarks.BENCHMARKS} == set(CELLS)


def test_a_cell_selects_on_validation_exactly_where_its_benchmark_has_a_validation_split():
    for built in CELLS.values():
        has_valid = "valid" in benchmarks.sizes(built.benchmark, built.task)
        assert built.selection == ("best_valid" if has_valid else "last")


def test_every_target_resolves_and_lists():
    for item in ITEMS:
        assert all(cell(member.id) is member for member in cells_of(item))
        assert item in listing.describe(item)
    for name in CELLS:
        assert listing.describe(name).startswith(name)
    for name in benchmarks.BENCHMARKS:
        assert name in listing.describe(name)
    overview = listing.describe()
    assert all(name in overview for name in (*ITEMS, *CELLS, *benchmarks.BENCHMARKS))


@pytest.mark.parametrize("resolve, name, known", [(cell, "nl6/unknown", "nl6/dno"), (cells_of, "tab9", "tab1"),
                                                  (listing.describe, "tab9", "tab1")])
def test_an_unknown_target_is_answered_with_the_names_there_are(resolve, name, known):
    with pytest.raises(ValueError, match=known):
        resolve(name)
