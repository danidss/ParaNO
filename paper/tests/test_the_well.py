"""The Well on its own terms: the projection against series sampled on both grids, the window rule, reads that survive
a stalled connection, and the hosted files' format, pins and loader."""

from __future__ import annotations

import dataclasses
import io
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from paper import benchmarks
from paper.__main__ import main
from paper.benchmarks import download, the_well
from paper.benchmarks.shape import DataShape
from paper.benchmarks.the_well import build, projection, store
from paper.benchmarks.the_well import source as upstream_source

SOURCES = upstream_source.SOURCES
FINE, COARSE = 16, 8


def periodic_series(points: int, frequencies, coefficients: torch.Tensor) -> torch.Tensor:
    """Samples of sum_k a_k cos(2 pi k t) + b_k sin(2 pi k t) at t = n / points."""
    t = torch.arange(points, dtype=torch.float64) / points
    return sum(a * torch.cos(2 * math.pi * k * t) + b * torch.sin(2 * math.pi * k * t)
               for k, (a, b) in zip(frequencies, coefficients))


def cosine_series(points: int, coefficients: torch.Tensor) -> torch.Tensor:
    """Samples of sum_k c_k cos(pi k t) at t = n / (points - 1), walls included."""
    t = torch.arange(points, dtype=torch.float64) / (points - 1)
    return sum(c * torch.cos(math.pi * k * t) for k, c in enumerate(coefficients))


def resolved_series(fine: int, coarse: int, wall: bool, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    """A random series of every mode the coarse axis resolves, sampled on the fine grid and on the coarse one."""
    if wall:
        coefficients = torch.randn(coarse - 1, dtype=torch.float64, generator=generator)
        return cosine_series(fine, coefficients), cosine_series(coarse, coefficients)
    coefficients = torch.randn((coarse + 1) // 2, 2, dtype=torch.float64, generator=generator)
    frequencies = range(len(coefficients))
    return periodic_series(fine, frequencies, coefficients), periodic_series(coarse, frequencies, coefficients)


@pytest.mark.parametrize("wall", [False, True])
def test_truncation_samples_a_resolved_series_exactly(wall):
    fine, coarse = resolved_series(FINE, COARSE, wall, torch.Generator().manual_seed(0))
    truncate = projection.truncate_wall if wall else projection.truncate_periodic
    torch.testing.assert_close(truncate(fine, COARSE, 0), coarse, rtol=0, atol=1e-12)


@pytest.mark.parametrize("frequency", [COARSE // 2, COARSE // 2 + 1, FINE // 2 - 1])
def test_periodic_truncation_removes_the_coarse_nyquist_and_above(frequency):
    fine = periodic_series(FINE, [frequency], torch.tensor([[1.0, 0.5]], dtype=torch.float64))
    assert projection.truncate_periodic(fine, COARSE, 0).abs().max() < 1e-12


def test_wall_truncation_removes_the_coarse_nyquist_cosine():
    nyquist = cosine_series(FINE, torch.eye(COARSE, dtype=torch.float64)[COARSE - 1])
    assert projection.truncate_wall(nyquist, COARSE, 0).abs().max() < 1e-12


@pytest.mark.parametrize("task", SOURCES)
def test_projection_acts_on_each_axis_by_its_boundary_and_keeps_its_own_output(task, tiny_source):
    source, generator = tiny_source(SOURCES[task]), torch.Generator().manual_seed(1)
    (fine_x, coarse_x), (fine_y, coarse_y) = (resolved_series(*sizes, wall, generator) for *sizes, wall in
                                              zip(source.grid, source.coarse, source.walls))
    projected = projection.project(fine_x.view(-1, 1) * fine_y.view(1, -1), source)
    torch.testing.assert_close(projected, coarse_x.view(-1, 1) * coarse_y.view(1, -1), rtol=0, atol=1e-11)
    once = projection.project(torch.randn(3, *source.grid, dtype=torch.float64, generator=generator), source)
    on_coarse = dataclasses.replace(source, grid=source.coarse)
    torch.testing.assert_close(projection.project(once, on_coarse), once, rtol=0, atol=1e-12)


def test_window_starts_are_uniform_over_valid_starts_and_fixed_by_identity_alone():
    source, width = SOURCES["rayleigh_benard"], 20
    identities = [(f"train/file{number}.hdf5", index) for number in range(20) for index in range(50)]
    starts = [build.window_start(source, path, index) for path, index in identities]
    valid = source.frames - store.WINDOW + 1
    assert min(starts) == 0 and max(starts) == valid - 1
    assert max(Counter(start // width for start in starts).values()) < 2 * len(starts) * width / valid
    assert starts == [build.window_start(source, path, index) for path, index in reversed(identities)][::-1]


@pytest.mark.parametrize("task", SOURCES)
def test_a_split_lists_one_upstream_file_per_pair_of_parameter_values(task):
    source = SOURCES[task]
    names = upstream_source.files(source, "valid")
    assert len(set(names)) == len(names) == math.prod(len(values) for values in source.values)
    assert all(name.startswith(f"valid/{source.name}_{source.parameters[0]}_") for name in names)


def test_a_range_read_that_times_out_mid_body_is_retried(monkeypatch):
    payload, calls = bytes(range(256)) * 4, []

    class Response(io.BytesIO):
        def __init__(self, request, stall):
            start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
            super().__init__(payload[start : end + 1])
            self.stall, self.headers = stall, {"Content-Range": f"bytes {start}-{end}/{len(payload)}"}

        def read(self, *args):
            if self.stall:
                raise TimeoutError("The read operation timed out")
            return super().read(*args)

        def geturl(self):
            return "https://cdn/file"

    def urlopen(request, timeout):
        calls.append(request.get_header("Range"))
        return Response(request, stall=len(calls) == 2)  # the first body read after resolving stalls

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(upstream_source, "RETRY_SECONDS", (0,))
    remote = upstream_source.RemoteFile("https://origin/file")
    remote.seek(100)
    buffer = bytearray(50)
    assert remote.readinto(buffer) == 50 and bytes(buffer) == payload[100:150]
    assert calls == ["bytes=0-0", "bytes=100-149", "bytes=100-149"]


def test_a_shear_flow_file_of_the_first_version_is_refused(upstream):
    source = SOURCES["shear_flow"]
    path = upstream_source.files(source, "test")[0]
    with h5py.File(upstream / source.base.removeprefix("https://") / path, "a") as file:
        del file["scalars/width"]
    with pytest.raises(ValueError, match="v2.0"):
        build.build_file(("shear_flow", path))


@pytest.fixture
def built(upstream, tmp_path, monkeypatch):
    """Rayleigh-Benard built into the data folder, with its arrays pinned."""
    monkeypatch.setenv("PAPER_DATA", str(tmp_path / "data"))
    paths = build.build("rayleigh_benard", download.data_root() / store.REPOSITORY, workers=1)
    pins = {store.file_path("rayleigh_benard", split): store.array_digests(path)
            for split, path in zip(upstream_source.SPLITS, paths)}
    monkeypatch.setattr(store, "FILES", {**store.FILES, **pins})
    return dict(zip(upstream_source.SPLITS, paths))


def test_a_split_file_holds_its_arrays_as_written_and_other_files_are_refused(built, tmp_path):
    arrays = store.read(built["test"])
    copy = store.write_split(tmp_path / "copy.h5", SOURCES["rayleigh_benard"], "test", arrays)
    assert store.array_digests(copy) == store.array_digests(built["test"])
    with h5py.File(tmp_path / "other.h5", "w") as file:
        file.attrs["format"] = "other/1"
    with pytest.raises(ValueError, match=store.FORMAT):
        store.read(tmp_path / "other.h5")
    with pytest.raises(ValueError, match="one row per trajectory"):
        store.write_split(tmp_path / "short.h5", SOURCES["rayleigh_benard"], "test", {**arrays, "starts": [0]})


def test_a_file_is_read_only_if_every_array_has_its_pinned_sha256(built):
    assert store.fetch("rayleigh_benard", "valid") == built["valid"]
    with h5py.File(built["valid"], "r+") as file:
        file["starts"][0] += 1
    with pytest.raises(ValueError, match="starts"):
        store.fetch("rayleigh_benard", "valid")


@pytest.mark.parametrize("split", upstream_source.SPLITS)
def test_a_loaded_split_rolls_out_the_files_windows_in_their_order(built, split):
    loaded = benchmarks.load("the_well", "rayleigh_benard", split)
    windows = torch.from_numpy(store.read(built[split])["trajectories"])
    inputs, targets = loaded[:]
    assert torch.equal(inputs, windows[:, : store.INPUT_STEPS].flatten(1, 2))
    assert torch.equal(targets, windows[:, store.INPUT_STEPS :])
    assert DataShape.of(loaded) == benchmarks.shape("the_well", "rayleigh_benard")



def test_a_dataset_hashed_in_row_slices_has_the_whole_arrays_digest(tmp_path):
    arrays = {"windows": np.arange(7 * 2 * 3, dtype=np.float32).reshape(7, 2, 3),
              "names": np.array([f"file{number}.hdf5" for number in range(7)], dtype="S")}
    with h5py.File(tmp_path / "rows.h5", "w") as file:
        for key, array in arrays.items():
            file.create_dataset(key, data=array)
        for key, array in arrays.items():
            assert store.rows_sha256(file[key], rows=3) == store.array_sha256(array)

def test_the_pins_name_every_split_file_each_by_every_array():
    assert set(store.FILES) == {store.file_path(task, split) for task in the_well.TASKS
                                for split in upstream_source.SPLITS}
    for pins in store.FILES.values():
        assert set(pins) == set(store.DTYPES)
        assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in pins.values())


def test_only_the_well_is_built_from_upstream(capsys):
    with pytest.raises(SystemExit) as exited:
        main(["data", "geo_pde", "--build"])
    assert exited.value.code == 2 and "only the_well" in capsys.readouterr().err


def test_the_card_lists_exactly_the_hosted_files_and_their_sizes():
    card = (Path(the_well.__file__).parent / "CARD.md").read_text(encoding="utf-8")
    listed = {path: int(count.replace(",", "")) for path, count in
              re.findall(r"^\| `([^`]+)` \| ([\d,]+) \|$", card, re.MULTILINE)}
    assert listed == {store.file_path(task, split): size for task in the_well.TASKS
                      for split, size in the_well.sizes(task).items()}
