from __future__ import annotations

import math
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import Any, Literal

from parano.budget import widest_width_within
from parano.fourier import rfft_shape
from parano.inverse_fft import INVERSE_FFTS
from parano.littlewood_paley import band_count

LINEAR_MODE_FRACTION = 0.5  # The linear branch keeps half of each axis's modes in every configuration of the paper.


def fraction_of_modes(grid: tuple[int, ...], fraction: float) -> tuple[int, ...]:
    """Tab. A1 states modes as a fraction of each axis's modes up to Nyquist; rounding up keeps every axis non-empty.
    The fraction is read as the decimal it prints as, since a float's binary value would make 0.14 of 50 modes 8."""
    exact = Fraction(str(fraction))
    if not 0 < exact <= 1:
        raise ValueError(f"fraction must lie in (0, 1]; got {fraction!r}.")
    return tuple(math.ceil(exact * n) for n in rfft_shape(tuple(grid)))


def _positive(name: str, value: Any) -> int:
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    return int(value)


def _positive_tuple(name: str, value: Any) -> tuple[int, ...]:
    if isinstance(value, (int, float, str)):
        raise ValueError(f"{name} needs one entry per axis; got {value!r}.")
    return tuple(_positive(name, v) for v in value)


@dataclass(frozen=True)
class ParaNOConfig:
    """``grid`` is the training grid, which fixes the band count. ``in_channels`` counts the data's channels only:
    with ``grid_coordinates`` the model builds the lattice of whatever grid comes in, so it runs at any resolution."""

    in_channels: int
    out_channels: int
    grid: tuple[int, ...]
    width: int
    depth: int = 7
    rank: int = 8
    linear_rank: int = 8
    modes: tuple[int, ...] | None = None
    linear_modes: tuple[int, ...] | None = None
    time_steps: int | None = None
    grid_coordinates: bool = False
    inverse_fft: Literal["hermitian", "packed"] = "hermitian"

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        for name in ("in_channels", "out_channels", "width", "depth", "rank", "linear_rank"):
            set_(self, name, _positive(name, getattr(self, name)))
        set_(self, "grid", _positive_tuple("grid", self.grid))
        if self.time_steps is not None:
            set_(self, "time_steps", _positive("time_steps", self.time_steps))
        if not isinstance(self.grid_coordinates, bool):
            raise ValueError(f"grid_coordinates must be True or False; got {self.grid_coordinates!r}.")
        if self.inverse_fft not in INVERSE_FFTS:
            raise ValueError(f"inverse_fft must be one of {tuple(INVERSE_FFTS)}; got {self.inverse_fft!r}.")
        if self.inverse_fft == "packed" and self.grid[-1] % 2:
            raise ValueError(f"The packed inverse FFT needs an even last axis; the grid is {self.grid}.")
        if self.num_bands < 3:
            raise ValueError(f"The grid {self.grid} has {self.num_bands} bands; at least 3 are needed.")

        cap = rfft_shape(self.grid)
        modes = cap if self.modes is None else _positive_tuple("modes", self.modes)
        linear = (fraction_of_modes(self.grid, LINEAR_MODE_FRACTION) if self.linear_modes is None
                  else _positive_tuple("linear_modes", self.linear_modes))
        for name, value in (("modes", modes), ("linear_modes", linear)):
            if len(value) != len(self.grid) or any(m > c for m, c in zip(value, cap)):
                raise ValueError(f"{name}={value} must have one entry per axis, each at most {cap}.")
        set_(self, "modes", modes)
        set_(self, "linear_modes", linear)

    @classmethod
    def for_budget(cls, parameters: int, **fields: Any) -> ParaNOConfig:
        """The widest model with at most ``parameters`` real parameters: a convenience, since the paper's widths follow
        no single rule and are set by hand."""
        from parano.model import ParaNO  # the model module imports this one

        return cls(**fields, width=widest_width_within(parameters, lambda width: ParaNO(cls(**fields, width=width))))

    @property
    def num_bands(self) -> int:
        return band_count(self.grid)

    def to_dict(self) -> dict[str, Any]:
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        return {name: list(value) if isinstance(value, tuple) else value for name, value in values.items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParaNOConfig:
        """The exact inverse of ``to_dict``: a missing setting would take its default, and a model built with it can
        compute another function than the one saved."""
        names = {f.name for f in fields(cls)}
        if unknown := set(data) - names:
            raise ValueError(f"Unknown ParaNO settings: {sorted(unknown)}.")
        if missing := names - set(data):
            raise ValueError(f"Missing ParaNO settings: {sorted(missing)}.")
        return cls(**data)
