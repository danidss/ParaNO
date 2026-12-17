"""Every TheNL6 file was made with the recipe nl6 holds, which `nl6 build` documents as the published one. The
reference is each published file's own record of its recipe, pinned with its bytes by SHA-256, so no value is copied
here. One split per task stands for its files: the test split, which reproduce-check downloads anyway. Only that job
runs this folder, since it needs the network; a bare pytest at the root skips hidden folders."""

from __future__ import annotations

import dataclasses
import json

import h5py
import pytest

import nl6
from nl6 import generators, splits


def as_recorded(value):
    """As a split file records it, in JSON, where a tuple becomes a list."""
    return json.loads(json.dumps(value))


@pytest.mark.parametrize("name", list(nl6.TASKS))
def test_the_published_test_split_was_made_with_the_recipe_nl6_holds(name):
    task = nl6.task(name)
    with h5py.File(nl6.fetch(name, "test"), "r") as handle:
        recorded = dict(handle.attrs)
    assert json.loads(recorded["params"]) == as_recorded(dataclasses.asdict(task.params))
    assert json.loads(recorded["constants"]) == as_recorded(task.constants)
    assert (recorded["seed"], recorded["split_seed"]) == (generators.SEED, splits.SEED)
