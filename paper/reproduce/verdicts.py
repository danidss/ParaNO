"""How a value is judged: a seed against its record, within a tolerance whose reason is stated beside it, and a cell
or claim against the paper, at the digits the paper prints."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import torch

# Two GPU types on the locked environment score the same weights within 8.7e-6 of each other: an L40S against the
# A100 that wrote the records.
STRICT_TOLERANCE = 1e-5
# Another device, or another build of torch, adds in another order. The product, rounded up to a power of ten:
#   1.7e-4, a CPU's largest per-sample gap over the first 4 test samples of every seed of one cell per path;
#   x 1.88, how far the largest gap grows from those samples to every test sample, on one GPU's scores;
#   x 10, for the devices that were not measured.
PORTABLE_TOLERANCE = 1e-2
LOCK_FILE = Path(__file__).resolve().parents[2] / "uv.lock"

MATCHES = "matches"
KNOWN_DIFFERENCE = "known difference"
DIFFERS = "differs"


@dataclass(frozen=True)
class Verdict:
    kind: str
    reason: str | None = None

    def __str__(self) -> str:
        return f"{self.kind}: {self.reason}" if self.reason else self.kind

    @property
    def fails(self) -> bool:
        return self.kind == DIFFERS


def against_paper(shown: bool, known_difference: str | None = None) -> Verdict:
    """A value the paper does not show is a known difference only where ``reported.toml`` gives the reason."""
    if shown:
        return Verdict(MATCHES)
    return Verdict(KNOWN_DIFFERENCE, known_difference) if known_difference else Verdict(DIFFERS)


def inherited_difference(verdicts) -> str | None:
    """A value computed from a cell with a known difference carries that cell's reason."""
    return next((verdict.reason for verdict in verdicts if verdict.kind == KNOWN_DIFFERENCE), None)


def tally(verdicts) -> str:
    counts = {kind: sum(verdict.kind == kind for verdict in verdicts) for kind in (MATCHES, KNOWN_DIFFERENCE, DIFFERS)}
    return f"{counts[MATCHES]} match, {counts[KNOWN_DIFFERENCE]} known difference, {counts[DIFFERS]} differ"


def check_strict_environment(device: torch.device, lock: Path = LOCK_FILE) -> None:
    """STRICT_TOLERANCE was measured on GPUs running the lock's CUDA build of torch, and holds nowhere else."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(f"--strict scores on a CUDA device only; the device is {device}.")
    locked = locked_cuda_torch(lock)
    if torch.__version__ not in locked:
        raise RuntimeError(f"--strict needs the lock's CUDA build of torch ({', '.join(sorted(locked))}); this is "
                           f"{torch.__version__}. Run it in the environment `uv sync --no-group cpu --group cu126` builds.")


def locked_cuda_torch(lock: Path = LOCK_FILE) -> set[str]:
    """The lock also holds a CPU build and PyPI's, which is built for another CUDA."""
    if not lock.exists():
        raise RuntimeError(f"--strict reads the locked torch from {lock}, which is missing; run it from a clone of "
                           "the repository.")
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    return {package["version"] for package in packages if package["name"] == "torch" and "+cu" in package["version"]}
