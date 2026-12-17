"""The headline claims as functions of ParaNO's recorded means and the baselines' printed values, so each claim is
recomputed rather than restated. Each outcome names the task and the baseline it lands on, as the text does."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial

from paper.reported import Claim, Printed

Means = Mapping[str, float]
Baselines = Mapping[str, Mapping[str, Printed]]


@dataclass(frozen=True)
class Outcome:
    value: float
    on: str | None = None
    over: str | None = None


def strongest_baseline(printed: Mapping[str, Printed]) -> tuple[str, float]:
    name = min(printed, key=lambda baseline: printed[baseline].value)
    return name, printed[name].absolute


def error_reduction(cells: Sequence[str], means: Means, baselines: Baselines) -> Outcome:
    (cell,) = cells
    name, error = strongest_baseline(baselines[cell])
    return Outcome(1 - means[cell] / error, cell, name)


def margins(cells: Sequence[str], means: Means, baselines: Baselines) -> list[Outcome]:
    """The strongest baseline's error over ParaNO's, on the tasks ParaNO wins: the text gives margins only there."""
    outcomes = []
    for cell in cells:
        name, error = strongest_baseline(baselines[cell])
        if means[cell] < error:
            outcomes.append(Outcome(error / means[cell], cell, name))
    return outcomes


def margin(cells: Sequence[str], means: Means, baselines: Baselines, *, extreme=min) -> Outcome:
    return extreme(margins(cells, means, baselines), key=lambda outcome: outcome.value, default=Outcome(math.nan))


def tasks_won(cells: Sequence[str], means: Means, baselines: Baselines) -> Outcome:
    return Outcome(len(margins(cells, means, baselines)) / len(cells))


MEASURES = {
    "error_reduction": error_reduction,
    "tasks_won": tasks_won,
    "smallest_margin": partial(margin, extreme=min),
    "largest_margin": partial(margin, extreme=max),
}


def outcome(claim: Claim, means: Means, baselines: Baselines) -> Outcome:
    return MEASURES[claim.measure](claim.derives_from, means, baselines)


def holds(claim: Claim, result: Outcome) -> bool:
    """Every printed form shows the value, and the task and baseline are the ones the text names."""
    named = all(stated in (None, found) for stated, found in ((claim.on, result.on), (claim.over, result.over)))
    return named and all(printed.shows(result.value) for printed in claim.printed)
