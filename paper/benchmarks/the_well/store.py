"""TheWell-ParaNO's files: one per split of each task, holding one projected window per trajectory and the trajectory's
provenance (source file, index in it, physical parameters, window start, and the SHA-256 of the stored float32 frames
the window was projected from). A file is identified by the SHA-256 of each array it holds, since its bytes also depend
on the HDF5 library that wrote it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from paper.benchmarks.download import local_or_downloaded
from paper.benchmarks.the_well.source import Source

FORMAT = "thewell-parano/1"
REPOSITORY = "danidss/TheWell-ParaNO"
REVISION = "42dd4ecda51392b895b3aba6befc2e12caa66890"
WINDOW = 20
INPUT_STEPS = 10
HASHED_ROWS = 64  # about 170 MB of shear flow's windows
DTYPES = {"trajectories": "float32", "parameters": "float64", "starts": "int32", "index": "int32", "source": "S",
          "sha256": "S64"}
FILES: dict[str, dict[str, str]] = {
    "rayleigh_benard/train.h5": {
        "trajectories": "7ebb0ec3f6861190b8edfd361756b1b9d8a5a3b2c5f059dd923d3c9c83bd6862",
        "parameters": "8f206cc5165e66b0456cc0b3f6af8e6adb469a1ac65d29892b6f9dda0baa0b65",
        "starts": "2e053c0d18cc381400577b36d1031badbbc2814d4d8a66a40d9b8ea0b1cb59f8",
        "index": "e8004abab55e1a3ee8b6fcae42a87bb91b1084eaa8e73da44852b9e41f63ac46",
        "source": "f128ef5831059036fddba956b5caa95c8e906e88fd562b59aa9c2baf34685d3b",
        "sha256": "70e721747b1b5da9c56e9aec1aefceec464c7074b93b48e3112790b5b35a0531",
    },
    "rayleigh_benard/valid.h5": {
        "trajectories": "73b3b8bca43c14849b6c064e4c6dee17ba14055c40bba75762ea8cbfc1490435",
        "parameters": "89d6bce428ccf60d7b88346e6f5791eb771840d2333cbaa8d4859ab76f4c1649",
        "starts": "1a2d0bb37626a3bf67c3664186bbfca6068c0936ef699b72c1594ff13aa91a9f",
        "index": "ecb4d3f98806375f065ab37940b54f89991ac0b3dcb3317e1db799c490bab044",
        "source": "ac55a4dbc14f85393d35b32c940cf9f1d4076321f3615b6b20853a15923e1690",
        "sha256": "5ce271ce2aa7f8854a013dce6c3a27894a681b928fe23f30c11f2b6c77c18ef4",
    },
    "rayleigh_benard/test.h5": {
        "trajectories": "582ae30007475df94100e63aa083b694dd03ad0585c14400551e73fa6bdff98a",
        "parameters": "89d6bce428ccf60d7b88346e6f5791eb771840d2333cbaa8d4859ab76f4c1649",
        "starts": "952e13bc1cd8360a916a89c116d26027017afc19c39eb0a2f31db972125b2f5f",
        "index": "ecb4d3f98806375f065ab37940b54f89991ac0b3dcb3317e1db799c490bab044",
        "source": "4f4d895b5940b7bf237858ead2b0306fcb4edbd4d235f44ebd1d8cfae14ff0f9",
        "sha256": "7e64938a924c5a6b485ecec588aea8f379605033eb5e685671b521a22acbeab1",
    },
    "shear_flow/train.h5": {
        "trajectories": "d6451481c23e33b8ffa994853934fc681095515f72e9972b0f2a00c12c680cd7",
        "parameters": "facf5cdb72e4d639c83c4ca7b186a3f3632351343a9199265bbd8e43ea538420",
        "starts": "46fdf95632ed1908ba69dd05569941c46e2cd6ecc66010007a298edab7e5b976",
        "index": "6ee96c7176c30c5fb8608f227bbea9d1f0df5182fb40504378cbab5b1f8b64dd",
        "source": "422d256ad1929461a751ba615673d801516f8fb330ea7d4037a0b4dda4851f94",
        "sha256": "8d357aca99ccd7e2eb482b5ff2de01796ac2777db3868e766fb5cdf28ee3abda",
    },
    "shear_flow/valid.h5": {
        "trajectories": "fc9ab9a964f56f4df47e21060b7db6455215aef92e539e9e0a3fcdebba6db055",
        "parameters": "34104a3f5aa21240b8a65e7303a238347e9b7438d6c756e0fabd2edad6b14b37",
        "starts": "6bf22df879884bd15def2757452acc2dd6c792f8651d9ad9e36699db2125061d",
        "index": "55eb8f4c2095194e8c81ffb69e0529253060769a2eb52ef99a152ada40984b32",
        "source": "9380ef61ba3cd09e699d2c05e8f7200ed98007828394e4e27b2c12b753a22434",
        "sha256": "ab839fab6f4e6315a031ff673b8dbbb8c9394510c2c3847bc96b7b86476ecff8",
    },
    "shear_flow/test.h5": {
        "trajectories": "3d9efffef8c5b304b150978b55871a13bd627fddd4fd5268c6f4cebeced1f5ac",
        "parameters": "34104a3f5aa21240b8a65e7303a238347e9b7438d6c756e0fabd2edad6b14b37",
        "starts": "40b7a7ec4741b62fad9aca5c37c8a43c7fc991464dcd21fd8b5a18bdee5f2d78",
        "index": "55eb8f4c2095194e8c81ffb69e0529253060769a2eb52ef99a152ada40984b32",
        "source": "7ddb671510e912b27d9435107e73f4d2988e526176e4feeeae39d0e2916cdd87",
        "sha256": "bec36cd73a2ba60074f7224ac5414cd55e101fbdcdca4f02cf28731333b86172",
    },
}


def file_path(task: str, split: str) -> str:
    return f"{task}/{split}.h5"


def write_split(path: str | Path, source: Source, split: str, arrays: dict[str, np.ndarray]) -> Path:
    """``arrays`` hold one row per trajectory, in the order the split lists its source files."""
    if set(arrays) != set(DTYPES) or len({len(array) for array in arrays.values()}) != 1:
        raise ValueError(f"A split file holds {', '.join(DTYPES)}, with one row per trajectory each.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(format=FORMAT, dataset=source.name, split=split, fields=json.dumps(source.fields),
                            walls=json.dumps(source.walls), grid=json.dumps(source.coarse), window=WINDOW,
                            input_steps=INPUT_STEPS, upstream=source.base)
        for key, dtype in DTYPES.items():
            handle.create_dataset(key, data=np.asarray(arrays[key], dtype=dtype))
    return path


def read(path: str | Path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as handle:
        if handle.attrs.get("format") != FORMAT:
            raise ValueError(f"{path} is not a {FORMAT} file.")
        return {key: handle[key][()] for key in DTYPES}


def fetch(task: str, split: str) -> Path:
    """A file built from upstream passes the same check as a downloaded one, since only its arrays are pinned."""
    name = file_path(task, split)
    pins = FILES[name]
    local = local_or_downloaded(REPOSITORY, REVISION, name)
    found = array_digests(local)
    if found != pins:
        differing = sorted(key for key in pins.keys() | found.keys() if pins.get(key) != found.get(key))
        raise ValueError(f"{local} is not TheWell-ParaNO's {name}: its {', '.join(differing)} differ from the pinned "
                         "SHA-256; delete it to download the published file.")
    return local


def array_digests(path: str | Path) -> dict[str, str]:
    with h5py.File(path, "r") as handle:
        return {key: rows_sha256(handle[key]) for key in handle}


def rows_sha256(array, rows: int = HASHED_ROWS) -> str:
    """A few rows in memory at a time, so a split of several GB is checked in little memory. Consecutive C-ordered
    slices along the first axis concatenate to the whole array's bytes, so the digest is ``array_sha256``'s."""
    digest = hashlib.sha256()
    for start in range(0, len(array), rows):
        digest.update(np.ascontiguousarray(array[start : start + rows]))
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
