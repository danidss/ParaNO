"""The Well's port against the code before the release that built the paper's files, kept unchanged in
``the_well_before_port/`` as the reference the port preserves: the same projection in float64, the same windows, and
split by split the arrays the archived build wrote, which are what the hosted files are pinned by."""

from __future__ import annotations

import functools
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from paper.__main__ import main
from paper.benchmarks import download, the_well
from paper.benchmarks.the_well import build, projection, store
from paper.benchmarks.the_well import source as upstream_source

ARCHIVED = Path(__file__).parent / "the_well_before_port"
ARCHIVED_MODULES = ("well", "projection", "store", "build")
TASKS = tuple(upstream_source.SOURCES)


@pytest.fixture(scope="module")
def archived():
    """The archived modules import one another by bare names, so they are imported from their folder, then taken out
    of ``sys.modules``, where those names could shadow other modules."""
    sys.path.insert(0, str(ARCHIVED))
    try:
        modules = {name: importlib.import_module(name) for name in ARCHIVED_MODULES}
    finally:
        sys.path.remove(str(ARCHIVED))
        for name in ARCHIVED_MODULES:
            sys.modules.pop(name, None)
    return SimpleNamespace(**modules)


@pytest.fixture
def archived_upstream(archived, upstream, tiny_source, monkeypatch):
    """The archived build reads the port's tiny sources from the same fake upstream."""
    for key, source in list(archived.well.SOURCES.items()):
        monkeypatch.setitem(archived.well.SOURCES, key, tiny_source(source))
    return archived


def archived_key(archived, task: str) -> str:
    return next(key for key, source in archived.well.SOURCES.items() if source.name == task)


def archived_build(archived, task: str, out: Path) -> Path:
    """As the archived command built a dataset's file, in one process."""
    key = archived_key(archived, task)
    source = archived.well.SOURCES[key]
    records = {split: [archived.build.build_file((key, path, None)) for path in archived.well.files(source, split)]
               for split in archived.store.SPLITS}
    archived.store.write(out, source, records, {"files": {}})
    return out


def archived_arrays(path: Path, split: str) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as file:
        return {key: file[split][key][()] for key in file[split]}


@pytest.mark.parametrize("task", TASKS)
def test_every_split_the_port_builds_holds_the_arrays_the_archived_build_wrote(task, archived_upstream, tmp_path):
    reference = archived_build(archived_upstream, task, tmp_path / "archived.h5")
    for split, path in zip(upstream_source.SPLITS, build.build(task, tmp_path / "port", workers=1)):
        expected, built = archived_arrays(reference, split), store.read(path)
        assert built.keys() == expected.keys()
        for key, array in expected.items():
            assert built[key].dtype == array.dtype and np.array_equal(built[key], array), key
        assert store.array_digests(path) == {key: store.array_sha256(array) for key, array in expected.items()}


@pytest.mark.parametrize("task", TASKS)
def test_the_ported_projection_is_the_archived_one_in_float64(task, archived, tiny_source):
    port, before = tiny_source(upstream_source.SOURCES[task]), tiny_source(archived.well.SOURCES[archived_key(archived,
                                                                                                             task)])
    fields = torch.randn(3, 4, *port.grid, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    assert torch.equal(projection.project(fields, port), archived.projection.project(fields, before))


@pytest.mark.parametrize("task", TASKS)
def test_window_starts_at_the_published_frame_counts_are_the_archived_ones(task, archived):
    port, before = upstream_source.SOURCES[task], archived.well.SOURCES[archived_key(archived, task)]
    identities = [(path, index) for split in upstream_source.SPLITS for path in upstream_source.files(port, split)
                  for index in range(3)]
    assert ([build.window_start(port, path, index) for path, index in identities]
            == [archived.build.window_start(before, path, index) for path, index in identities])


def test_data_build_makes_files_that_pass_pins_taken_from_the_archived_build(archived_upstream, tmp_path, monkeypatch,
                                                                             capsys):
    pins = {}
    for task in TASKS:
        reference = archived_build(archived_upstream, task, tmp_path / f"{task}.h5")
        for split in upstream_source.SPLITS:
            pins[store.file_path(task, split)] = {key: store.array_sha256(array)
                                                  for key, array in archived_arrays(reference, split).items()}
    monkeypatch.setattr(store, "FILES", pins)
    monkeypatch.setenv("PAPER_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(the_well, "build_from_upstream", functools.partial(the_well.build_from_upstream, workers=1))
    assert main(["data", "the_well", "--build"]) == 0
    folder = download.data_root() / store.REPOSITORY
    assert capsys.readouterr().out.split() == [str(folder / name) for name in pins]
