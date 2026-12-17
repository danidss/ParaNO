from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from scipy.io import loadmat, savemat

import nl6
import paper.benchmarks.download
from nl6.files import write_split
from paper import benchmarks
from paper.benchmarks import geo_pde
from paper.benchmarks.download import fetch_pinned, file_sha256

PINNED = "1" * 40
MATLAB_7_3_HEADER = b"MATLAB 7.3 MAT-file, HDF5 schema 1.00 .".ljust(116) + bytes(8) + b"\x00\x02IM"
USERBLOCK = 512


def test_every_pin_is_a_sha256_and_every_revision_a_commit():
    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in geo_pde.FILES.values())
    for module in benchmarks.BENCHMARKS.values():
        assert re.fullmatch(r"[0-9a-f]{40}", module.REVISION)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake Hugging Face dataset repository at a pinned revision, which records every file downloaded from it."""
    served, downloads = tmp_path / "served", []

    def download(repository, path, *, repo_type, revision, local_dir):
        assert (repo_type, revision) == ("dataset", PINNED)
        downloads.append(path)
        target = Path(local_dir) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((served / path).read_bytes())
        return str(target)

    monkeypatch.setenv("PAPER_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(paper.benchmarks.download, "hf_hub_download", download)
    served.mkdir()
    return served, downloads


def test_a_pinned_file_is_downloaded_at_its_revision_once_and_checked(hub):
    served, downloads = hub
    (served / "file.bin").write_bytes(b"published")
    digest = file_sha256(served / "file.bin")
    first = fetch_pinned("owner/repo", PINNED, "file.bin", digest)
    assert fetch_pinned("owner/repo", PINNED, "file.bin", digest) == first
    assert first.read_bytes() == b"published" and downloads == ["file.bin"]
    first.write_bytes(b"changed")
    with pytest.raises(ValueError, match=digest):
        fetch_pinned("owner/repo", PINNED, "file.bin", digest)


def test_a_copy_already_in_the_data_folder_is_read_without_a_download(hub, tmp_path):
    _, downloads = hub
    local = tmp_path / "data" / "owner/repo" / "file.bin"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"own copy")
    assert fetch_pinned("owner/repo", PINNED, "file.bin", file_sha256(local)) == local
    assert downloads == []


def numbered(count: int, *shape: int, first: int = 0) -> np.ndarray:
    """Every value of sample i is first + i, so a loaded sample tells which source sample it is."""
    return np.broadcast_to(np.arange(first, first + count, dtype=np.float32).reshape(-1, *[1] * len(shape)),
                           (count, *shape)).copy()


def write_geo_pde_sources(folder: Path) -> None:
    """Every pinned file, at the real sample counts on tiny grids."""
    sources = {
        "navier_stokes/NavierStokes_V1e-5_N1200_T20.mat": {"u": numbered(1200, 4, 4, 20)},
        "darcy/piececonst_r421_N1024_smooth1.mat": {"coeff": numbered(1024, 6, 6), "sol": numbered(1024, 6, 6)},
        "darcy/piececonst_r421_N1024_smooth2.mat": {"coeff": numbered(1024, 6, 6, first=2000),
                                                    "sol": numbered(1024, 6, 6, first=2000)},
        "plasticity/plas_N987_T20.mat": {"input": numbered(987, 4), "output": numbered(987, 4, 3, 4, 20)},
    }
    for path, arrays in sources.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        savemat(str(folder / path), arrays)
    for task, prefix, channels in (("airfoil", "NACA_Cylinder", 5), ("pipe", "Pipe", 3)):
        (folder / task).mkdir(parents=True, exist_ok=True)
        for axis in "XY":
            np.save(folder / task / f"{prefix}_{axis}.npy", numbered(1210, 4, 3))
        np.save(folder / task / f"{prefix}_Q.npy", numbered(1210, channels, 4, 3))


def write_matlab_7_3(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """As MATLAB writes it: HDF5 behind a 128-byte MAT header in the userblock, each array in column-major order."""
    with h5py.File(path, "w", userblock_size=USERBLOCK) as file:
        for key, array in arrays.items():
            file.create_dataset(key, data=array.T)
    with open(path, "r+b") as file:
        file.write(MATLAB_7_3_HEADER)


def test_a_matlab_7_3_file_reads_as_the_same_arrays_saved_by_scipy(tmp_path):
    values = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    arrays = {"coeff": values, "sol": -values}
    savemat(str(tmp_path / "v5.mat"), arrays)
    write_matlab_7_3(tmp_path / "v7_3.mat", arrays)
    with pytest.raises(NotImplementedError):
        loadmat(tmp_path / "v7_3.mat")
    read, saved = (geo_pde.read_mat(tmp_path / name, *arrays) for name in ("v7_3.mat", "v5.mat"))
    assert all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(read, saved, strict=True))


def sample_numbers(tensor: torch.Tensor) -> list[int]:
    return tensor.flatten(1)[:, 0].round().int().tolist()


@pytest.mark.parametrize("task", geo_pde.TASKS)
def test_a_geo_pde_tasks_splits_are_disjoint_whole_samples_of_their_stated_sizes(task, tmp_path, monkeypatch):
    folder = tmp_path / geo_pde.REPOSITORY
    write_geo_pde_sources(folder)
    monkeypatch.setenv("PAPER_DATA", str(tmp_path))
    monkeypatch.setattr(geo_pde, "FILES", {path: file_sha256(folder / path) for path in geo_pde.FILES})
    read, fetch_pinned = [], geo_pde.fetch_pinned
    monkeypatch.setattr(geo_pde, "fetch_pinned", lambda *pin: read.append(pin[2]) or fetch_pinned(*pin))
    numbers = {}
    for split, size in benchmarks.sizes("geo_pde", task).items():
        before = len(read)
        loaded = benchmarks.load("geo_pde", task, split)
        assert set(read[before:]) == set(benchmarks.files("geo_pde", task, split))
        inputs, targets = loaded[:]
        numbers[split] = sample_numbers(inputs)
        assert numbers[split] == sample_numbers(targets) and len(set(numbers[split])) == size
    assert not set(numbers["train"]) & set(numbers["test"])
    assert set(read) == {path for path in geo_pde.FILES if path.startswith(f"{task}/")}


@pytest.mark.parametrize("name", ["dno", "vaw"])
def test_thenl6_splits_are_parano_datasets_of_nl6s_own_pairs(name, tmp_path, monkeypatch):
    task = nl6.task(name)
    count, grid = 3, (8, 8)
    generator = torch.Generator().manual_seed(0)
    if task.kind == "operator":
        arrays = {"inputs": torch.randn(count, len(task.fields), *grid, generator=generator),
                  "targets": torch.randn(count, len(task.targets), *grid, generator=generator)}
    else:
        arrays = {"trajectories": torch.randn(count, task.frames, len(task.fields), *grid, generator=generator),
                  "static": torch.randn(count, len(task.static), *grid, generator=generator)}
    arrays = {key: value.numpy() for key, value in arrays.items()} | {"attempts": np.ones(count, dtype=np.int32)}
    path = write_split(tmp_path / "test.h5", task, "test", list(range(count)), arrays)
    monkeypatch.setattr(nl6.benchmark, "fetch", lambda task_name, part: path)
    inputs, targets = benchmarks.load("nl6", name, "test")[:]
    expected_inputs, expected_targets = nl6.pairs(task, nl6.read_split(path).arrays)
    assert torch.equal(inputs, expected_inputs) and torch.equal(targets, expected_targets)
    assert benchmarks.shape("nl6", name).in_channels == expected_inputs.shape[1]


def test_the_geo_pde_card_lists_exactly_the_pinned_files():
    card = (Path(geo_pde.__file__).parent / "GEO_PDE_CARD.md").read_text(encoding="utf-8")
    assert dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", card, re.MULTILINE)) == geo_pde.FILES
