from __future__ import annotations

from dataclasses import dataclass

from parano import Recipe
from parano.pretrained import SEEDS
from paper import benchmarks
from paper.normalization import Normalizers

TABLES = {"geo_pde": "tab1", "the_well": "tab2", "nl6": "tab3"}


@dataclass(frozen=True)
class Cell:
    """One ParaNO entry of Tab. 1-3, with the settings Tab. A1 prints for it. ``mode_fraction`` is the paraproduct's
    share of each axis's modes; the linear branch keeps parano's default half. The channels, grid and time queries
    come from the data. ``inverse_fft`` is the convention the published weights compute."""

    benchmark: str
    task: str
    width: int
    mode_fraction: float
    recipe: Recipe
    normalizers: Normalizers
    grid_coordinates: bool = False
    inverse_fft: str = "hermitian"
    seeds: tuple[int, ...] = SEEDS

    @property
    def id(self) -> str:
        return f"{self.benchmark}/{self.task}"

    @property
    def selection(self) -> str:
        """The paper selects the epoch on a validation split where the benchmark has one, and takes the last
        epoch where it has none; the test split never selects."""
        return "best_valid" if benchmarks.has_valid_split(self.benchmark) else "last"

    @property
    def item(self) -> str:
        return TABLES[self.benchmark]
