from __future__ import annotations

import dataclasses
import io
import shutil
import urllib.request
import zlib
from pathlib import Path

import h5py
import huggingface_hub.constants
import numpy as np
import pytest
import torch

import parano.pretrained
import paper.benchmarks
import paper.benchmarks.nl6
import paper.models
import paper.reproduce.downloads
from parano import OperatorDataset, TimeQueryDataset, TrajectoryDataset
from parano.pretrained import SEEDS
from paper.benchmarks.shape import DataShape
from paper.benchmarks.the_well import source as upstream_source
from paper.cells import cell
from paper.train import checkpoint_folder, train_cell

SAMPLES = {"train": 6, "valid": 4, "test": 5}
PINNED = "0" * 40


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """The code pins published revisions, so a command's size line would otherwise ask the real hub for their
    listing."""
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)


@pytest.fixture
def synthetic_split():
    """Each cell's kind of data on an 8 x 8 grid, different in every split."""

    def synthetic_split(name: str, split: str):
        generator = torch.Generator().manual_seed(zlib.crc32(f"{name}/{split}".encode()))

        def random(*shape):
            return torch.randn(SAMPLES[split], *shape, generator=generator)

        if name in ("nl6/ks", "nl6/sqg"):
            return TrajectoryDataset(random(4, 1, 8, 8), input_steps=2, output_steps=2)
        if name.startswith("the_well/"):
            return TrajectoryDataset(random(4, 4, 8, 8), input_steps=2, output_steps=2)
        if name == "geo_pde/plasticity":
            return TimeQueryDataset(random(1, 8, 8), random(3 * 2, 8, 8), steps=3)
        return OperatorDataset(random(2, 8, 8), random(1, 8, 8))

    return synthetic_split


@pytest.fixture
def synthetic_benchmarks(synthetic_split, monkeypatch):
    for name, module in paper.benchmarks.BENCHMARKS.items():
        monkeypatch.setattr(module, "load", lambda task, split, name=name: synthetic_split(f"{name}/{task}", split))


@pytest.fixture
def tiny_models(monkeypatch):
    """Each cell's own config at one layer and rank 2, so a cell trains in a moment."""
    config_for = paper.models.config_for
    monkeypatch.setattr(paper.models, "config_for", lambda cell, shape: dataclasses.replace(
        config_for(cell, shape), depth=1, rank=2, linear_rank=2))


@pytest.fixture
def tiny_cell():
    def tiny_cell(name: str, **overrides):
        return dataclasses.replace(cell(name), width=4, **overrides)

    return tiny_cell


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake Hugging Face serving a folder as parano's model repository at a pinned revision."""
    root = tmp_path / "hub"

    def download(repository, path, *, revision):
        assert (repository, revision) == (parano.pretrained.REPOSITORY, PINNED)
        return str(root / path)

    def hosted_bytes(repository, paths):
        """The datasets the tests score are synthetic, so only the model repository is listed."""
        if repository.name != parano.pretrained.REPOSITORY:
            return None
        assert repository.revision == PINNED
        return sum((root / path).stat().st_size for path in paths)

    monkeypatch.setattr(parano.pretrained, "REVISION", PINNED)
    for module in (parano.pretrained, paper.models):
        monkeypatch.setattr(module, "hf_hub_download", download)
    monkeypatch.setattr(paper.reproduce.downloads, "hosted_bytes", hosted_bytes)
    return root


@pytest.fixture
def published(hub, tmp_path, tiny_cell, tiny_models, synthetic_split, synthetic_benchmarks, monkeypatch):
    """A one-epoch nl6/dno trained at the tiny data's shape, which the benchmark then states as its own."""
    base, seed = tiny_cell("nl6/dno"), SEEDS[0]
    trained = dataclasses.replace(base, recipe=dataclasses.replace(base.recipe, epochs=1))
    monkeypatch.setattr(paper.benchmarks.nl6, "shape", lambda task: DataShape.of(synthetic_split("nl6/dno", "train")))
    train_cell(trained, seed, out=tmp_path / "trained", device="cpu")
    folder = shutil.copytree(checkpoint_folder(tmp_path / "trained", trained, seed), hub / trained.id / f"s{seed}")
    return trained, folder


TINY_SOURCES = {"rayleigh_benard": {"grid": (16, 8), "coarse": (8, 4), "values": (("1e6", "1e7"), ("1",))},
                "shear_flow": {"grid": (8, 16), "coarse": (4, 8), "values": (("1e4",), ("1e-1", "1e0"))}}


@pytest.fixture
def tiny_source():
    """A source with its own fields, walls and parameters, on grids of at most 16 points and with frames for a few
    window starts, served by the fake upstream. It takes the sources of the code before the release too."""

    def tiny_source(source):
        return dataclasses.replace(source, base=f"https://upstream.test/{source.name}", frames=23,
                                   **TINY_SOURCES[source.name])

    return tiny_source


class RangeResponse(io.BytesIO):
    def __init__(self, body: bytes, url: str, size: int, start: int, end: int) -> None:
        super().__init__(body)
        self.url, self.headers = url, {"Content-Range": f"bytes {start}-{end}/{size}"}

    def geturl(self) -> str:
        return self.url


def write_upstream_files(root: Path, source, generator: np.random.Generator) -> None:
    """Every file of every split in The Well's layout. Files hold two or three trajectories, so a split's files do not
    all contribute the same number of windows."""
    for split in upstream_source.SPLITS:
        for number, name in enumerate(source.names()):
            path = root / source.base.removeprefix("https://") / split / name
            path.parent.mkdir(parents=True, exist_ok=True)
            count, (first, first_value, second, second_value) = 2 + number % 2, name[:-5].split("_")[-4:]
            fields = (count, source.frames, *source.grid)
            with h5py.File(path, "w") as file:
                file.attrs.update({"n_trajectories": count, first: float(first_value), second: float(second_value)})
                file.create_group("scalars").create_dataset("width", data=1.0)
                for field in source.fields[:2]:
                    file.create_dataset(f"t0_fields/{field}", data=generator.standard_normal(fields, np.float32))
                file.create_dataset("t1_fields/velocity", data=generator.standard_normal((*fields, 2), np.float32))


@pytest.fixture
def upstream(tiny_source, tmp_path, monkeypatch):
    """The Well's servers as a folder read by range requests, holding the files of every source's tiny twin."""
    root = tmp_path / "upstream"

    def urlopen(request, timeout):
        body = (root / request.full_url.removeprefix("https://")).read_bytes()
        start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        return RangeResponse(body[start : end + 1], request.full_url, len(body), start, end)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    for task, source in list(upstream_source.SOURCES.items()):
        tiny = tiny_source(source)
        monkeypatch.setitem(upstream_source.SOURCES, task, tiny)
        write_upstream_files(root, tiny, np.random.default_rng(zlib.crc32(task.encode())))
    return root
