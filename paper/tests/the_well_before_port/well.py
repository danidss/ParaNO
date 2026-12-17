"""The Well's rayleigh_benard and shear_flow as published: rayleigh_benard from Hugging Face at a pinned revision,
shear_flow v2.0 from Flatiron (Hugging Face still holds v1.0, whose valid and test splits copy train). Both are read by
range requests: the files are uncompressed and contiguous, so a trajectory's frames of one field are one read, and
nothing is downloaded whole."""

from __future__ import annotations

import contextlib
import http.client
import io
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass

import h5py
import numpy as np

SPLITS = ("train", "valid", "test")
RETRY_SECONDS = (30, 60, 120, 240)


@dataclass(frozen=True)
class Source:
    name: str
    base: str
    revision: str | None
    fields: tuple[str, ...]
    grid: tuple[int, int]
    coarse: tuple[int, int]
    walls: tuple[bool, bool]
    parameters: tuple[str, str]
    values: tuple[tuple[str, ...], tuple[str, ...]]
    frames: int = 200

    def names(self) -> list[str]:
        (first, second), (firsts, seconds) = self.parameters, self.values
        return sorted(f"{self.name}_{first}_{a}_{second}_{b}.hdf5" for a in firsts for b in seconds)


SOURCES = {
    "rb": Source("rayleigh_benard",
                 "https://huggingface.co/datasets/polymathic-ai/rayleigh_benard/resolve/"
                 "10e143ebedae8a9b1c699b95d5b1eb8feaae09b5/data",
                 "10e143ebedae8a9b1c699b95d5b1eb8feaae09b5",
                 ("buoyancy", "pressure", "velocity_x", "velocity_y"), grid=(512, 128), coarse=(128, 32),
                 walls=(False, True), parameters=("Rayleigh", "Prandtl"),
                 values=(("1e6", "1e7", "1e8", "1e9", "1e10"), ("1e-1", "2e-1", "5e-1", "1", "2", "5", "10"))),
    "shear": Source("shear_flow",
                    "https://sdsc-users.flatironinstitute.org/~polymathic/data/the_well/datasets/shear_flow/data",
                    None, ("tracer", "pressure", "velocity_x", "velocity_y"), grid=(256, 512), coarse=(64, 128),
                    walls=(False, False), parameters=("Reynolds", "Schmidt"),
                    values=(("1e4", "5e4", "1e5", "5e5"), ("1e-1", "2e-1", "5e-1", "1e0", "2e0", "5e0", "1e1"))),
}


def files(source: Source, split: str | None = None) -> list[str]:
    return [f"{s}/{name}" for s in (SPLITS if split is None else (split,)) for name in source.names()]


def _fetch(request: urllib.request.Request) -> tuple[bytes, str, http.client.HTTPMessage]:
    """One request read whole, with its final address and headers. A rate limit, a server error, a timeout or a
    dropped connection anywhere in it, opening or reading the body, is retried after a wait."""
    for wait in (*RETRY_SECONDS, None):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read(), response.geturl(), response.headers
        except urllib.error.HTTPError as error:
            if wait is None or error.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError):
            if wait is None:
                raise
        time.sleep(wait)
    raise AssertionError("unreachable")


class RemoteFile(io.RawIOBase):
    """A read-only file over HTTPS range requests. The redirect (Hugging Face sends each file to a signed CDN address)
    is followed once, so the origin sees one request per file however many reads follow."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._resolve()
        self.position = 0

    def _resolve(self) -> None:
        _, self.location, headers = _fetch(urllib.request.Request(self.url, headers={"Range": "bytes=0-0"}))
        self.size = int(headers["Content-Range"].rsplit("/", 1)[1])
        self.last_modified = headers.get("Last-Modified")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:
        end = min(self.position + len(buffer), self.size)
        if end <= self.position:
            return 0
        headers = {"Range": f"bytes={self.position}-{end - 1}"}
        try:
            data, _, _ = _fetch(urllib.request.Request(self.location, headers=headers))
        except urllib.error.HTTPError as error:
            if error.code != 403:  # a signed address that expired: resolve it again, once
                raise
            self._resolve()
            data, _, _ = _fetch(urllib.request.Request(self.location, headers=headers))
        if len(data) != end - self.position:
            raise http.client.IncompleteRead(data, end - self.position - len(data))
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


@contextlib.contextmanager
def open_file(source: Source, path: str) -> Iterator[tuple[h5py.File, RemoteFile]]:
    remote = RemoteFile(f"{source.base}/{path}")
    with io.BufferedReader(remote, buffer_size=1 << 20) as handle, h5py.File(handle, "r") as file:
        yield file, remote


def parameters(file: h5py.File, source: Source) -> dict[str, float]:
    return {name: float(file.attrs[name]) for name in source.parameters}


def trajectories(file: h5py.File) -> int:
    return int(file.attrs["n_trajectories"])


def check_version(file: h5py.File, source: Source, path: str) -> None:
    """The Well's own test for shear_flow v1.0, whose files lack the ``width`` scalar."""
    if source.name == "shear_flow" and "width" not in file["scalars"]:
        raise ValueError(f"{path} is shear_flow v1.0; v2.0 is required.")


def read_frames(file: h5py.File, source: Source, trajectory: int, frames: slice) -> np.ndarray:
    """(T, C, X, Y) float32 in ``source.fields`` order; velocity's components become channels."""
    scalars = [file[f"t0_fields/{name}"][trajectory, frames] for name in source.fields[:2]]
    velocity = file["t1_fields/velocity"][trajectory, frames]
    return np.stack([*scalars, velocity[..., 0], velocity[..., 1]], axis=1)
