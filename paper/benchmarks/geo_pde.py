"""The Geo-PDE benchmarks of Tab. 1, read from a re-host of the files the paper's runs read. Each file is pinned by
the SHA-256 of those bytes, since the original mirrors and archives could change under the same name."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from parano import OperatorDataset, TimeQueryDataset, TrajectoryDataset
from paper.benchmarks.download import data_root, fetch_pinned
from paper.benchmarks.shape import DataShape

TITLE = "Geo-PDE"
REPOSITORY = "danidss/GeoPDE-ParaNO"
REVISION = "93e598ba5a0bb037e679f13df546f893bd0d8c09"
LICENSE = "other"
SPLITS = ("train", "test")
FILES = {
    "navier_stokes/NavierStokes_V1e-5_N1200_T20.mat": "b4995d0180ec15f06878e17527fd3e08a8f504bbc059ee025caffad11a9a82c0",
    "darcy/piececonst_r421_N1024_smooth1.mat": "c8b1fd73a8bae85aa48afeb1fabd01204a03debe8e208524b72f615e13d2f664",
    "darcy/piececonst_r421_N1024_smooth2.mat": "c6522cf6cb3a8c4818268b2b07464a85e55ecd7206a23b4b1ac435bfae2e3eb5",
    "plasticity/plas_N987_T20.mat": "b58681e7777531b34889da46b506d2f18845c5d7b194859394dfd958cf28178f",
    "airfoil/NACA_Cylinder_X.npy": "23902420694ba8552e427480aa6b26c08ea4e7e0b2454ee83cd9e1d29060f35f",
    "airfoil/NACA_Cylinder_Y.npy": "710c77e42c3fe49edcfc951b59693511e12f5491f9dcb77a506f395178481155",
    "airfoil/NACA_Cylinder_Q.npy": "f79dfdaa3be95a5183981531e59b5a372cf3dd69986109f45426b3eb5410c58c",
    "pipe/Pipe_X.npy": "2ef591a0e3d69a54705a89fc656042bfe2a36abd387de5f24afeebd747527b6b",
    "pipe/Pipe_Y.npy": "2d140fb1293bb9f87aaf41424ec857e0e89b7925efbf50382f825602473c3ccb",
    "pipe/Pipe_Q.npy": "d1ed4458cfb47e490b3b2487deceb36e516449eca2566d22ef6e8b31492ae223",
}
DARCY_FILES = {"train": "darcy/piececonst_r421_N1024_smooth1.mat", "test": "darcy/piececonst_r421_N1024_smooth2.mat"}


@dataclass(frozen=True)
class Task:
    shape: DataShape
    train: int
    test: int


TASKS = {
    "navier_stokes": Task(DataShape(10, 1, (64, 64)), train=1000, test=200),
    "darcy": Task(DataShape(1, 1, (85, 85)), train=1000, test=200),
    "plasticity": Task(DataShape(1, 4, (101, 31), time_steps=20), train=900, test=80),
    "airfoil": Task(DataShape(2, 1, (221, 51)), train=1000, test=200),
    "pipe": Task(DataShape(2, 1, (129, 129)), train=1000, test=200),
}


def shape(task: str) -> DataShape:
    return TASKS[task].shape


def sizes(task: str) -> dict[str, int]:
    return {"train": TASKS[task].train, "test": TASKS[task].test}


def load(task: str, split: str) -> Dataset:
    return READERS[task](split)


def files(task: str, split: str) -> tuple[str, ...]:
    """Darcy's training and test sets were released as separate files."""
    if task == "darcy":
        return (DARCY_FILES[split],)
    return tuple(path for path in FILES if path.startswith(f"{task}/"))


def local_folder() -> Path:
    return data_root() / REPOSITORY


def download() -> list[Path]:
    return [fetch(path) for path in FILES]


def fetch(path: str) -> Path:
    return fetch_pinned(REPOSITORY, REVISION, path, FILES[path])


def read_mat(path: Path, *keys: str) -> list[np.ndarray]:
    """v7.3 files are HDF5, which scipy cannot read and h5py reads with the axes reversed."""
    try:
        from scipy.io import loadmat
    except ImportError as error:
        raise ImportError("Reading the Geo-PDE MATLAB files needs scipy: pip install scipy.") from error
    try:
        data = loadmat(path)
        return [np.asarray(data[key], dtype=np.float32) for key in keys]
    except (NotImplementedError, ValueError):
        import h5py

        with h5py.File(path, "r") as handle:
            return [np.asarray(handle[key], dtype=np.float32).transpose() for key in keys]


def read_navier_stokes(split: str) -> Dataset:
    (u,) = read_mat(fetch("navier_stokes/NavierStokes_V1e-5_N1200_T20.mat"), "u")
    frames = torch.from_numpy(u).permute(0, 3, 1, 2).unsqueeze(2)
    train, test = torch.randperm(len(frames), generator=torch.Generator().manual_seed(42)).split([1000, len(frames) - 1000])
    return TrajectoryDataset(frames[{"train": train, "test": test}[split]], input_steps=10, output_steps=10)


def read_darcy(split: str) -> Dataset:
    """The paper's 85 x 85 grid: every fifth point of the released 421-point fields."""
    count = sizes("darcy")[split]
    fields = read_mat(fetch(DARCY_FILES[split]), "coeff", "sol")
    return OperatorDataset(*(torch.from_numpy(field[:count])[:, None, ::5, ::5].contiguous() for field in fields))


def read_plasticity(split: str) -> Dataset:
    profile, output = read_mat(fetch("plasticity/plas_N987_T20.mat"), "input", "output")
    n, width, height, steps, fields = output.shape
    x = torch.from_numpy(profile)[:, None, :, None].expand(n, 1, width, height)
    y = torch.from_numpy(output).permute(0, 3, 4, 1, 2).reshape(n, steps * fields, width, height)
    rows = {"train": slice(0, 900), "test": slice(n - 80, n)}[split]
    return TimeQueryDataset(x[rows].contiguous(), y[rows].contiguous(), steps=steps)


def mesh_reader(task: str, prefix: str, channel: int):
    def read(split: str) -> Dataset:
        rows = {"train": slice(0, 1000), "test": slice(1000, 1200)}[split]
        mesh = [np.load(fetch(f"{task}/{prefix}_{axis}.npy"), mmap_mode="r")[rows] for axis in "XY"]
        solution = np.load(fetch(f"{task}/{prefix}_Q.npy"), mmap_mode="r")[rows, channel]
        x = torch.from_numpy(np.stack(mesh, axis=1).astype(np.float32))
        y = torch.from_numpy(np.ascontiguousarray(solution, dtype=np.float32))[:, None]
        return OperatorDataset(x.contiguous(), y.contiguous())

    return read


READERS = {
    "navier_stokes": read_navier_stokes,
    "darcy": read_darcy,
    "plasticity": read_plasticity,
    "airfoil": mesh_reader("airfoil", "NACA_Cylinder", channel=4),
    "pipe": mesh_reader("pipe", "Pipe", channel=0),
}
