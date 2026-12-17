"""What ``reproduce`` prints: one printer per item, each returning its lines with the verdicts it gave, so the exit
code sees every ``differs``. Per-seed values are in the tables' units, x1e-3."""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache

from paper.cells import CELLS, Cell, cell, cells_of
from paper.listing import SELECTIONS
from paper.reported import Reported
from paper.reproduce.claims import holds, outcome
from paper.reproduce.scoring import SeedScore
from paper.reproduce.verdicts import Verdict, against_paper, inherited_difference, tally

TABLE_UNITS = 1e3
WIDTH = max(map(len, CELLS))


@dataclass(frozen=True)
class Printout:
    lines: list[str]
    verdicts: list[Verdict]


class Report:
    """``judged`` is False for checkpoints of one's own, which the paper says nothing about. A cell is judged only on
    every seed it was published for."""

    def __init__(self, reported: Reported, scores: Mapping[str, Sequence[SeedScore]], *, seeds: Sequence[int],
                 judged: bool, setting: str, tolerance: float) -> None:
        self.reported, self.scores, self.seeds = reported, scores, tuple(seeds)
        self.judged, self.setting, self.tolerance = judged, setting, tolerance
        self.cell_verdict = cache(self._cell_verdict)

    def item(self, target: str) -> Printout:
        if target in CELLS:
            return self.table(cell(target).item, (cell(target),))
        printer = {"fig1": self.figure_1, "fig5": self.figure_5, "claims": self.claims}.get(target)
        return printer() if printer else self.table(target, cells_of(target))

    def table(self, item: str, cells: Sequence[Cell]) -> Printout:
        seeds = " ".join(map(str, self.seeds))
        lines = [f"{item}  ParaNO, relative L2 test error (x1e-3), {SELECTIONS[cells[0].selection]}, seeds {seeds}, "
                 f"{self.setting}"]
        verdicts = []
        for member in cells:
            verdict = self.cell_verdict(member.id)
            lines.append(self.cell_line(member.id, verdict))
            lines.extend(self.seed_line(score) for score in self.scores[member.id])
            verdicts.extend([verdict] if verdict else [])
        return Printout([*lines, self.summary(item, verdicts)], verdicts)

    def figure_1(self) -> Printout:
        figure = self.reported.figure_1
        lines, verdicts = ["fig1  ParaNO's point in Fig. 1: its parameter count and its Navier-Stokes error"], []
        if self.judged:
            counts = sorted({score.parameters for score in self.scores[figure.derives_from]})
            parameters = against_paper(all(figure.parameters.shows(count) for count in counts))
            counted = " ".join(figure.parameters.render(count) for count in counts)
            lines.append(f"{'parameters':<{WIDTH}}  paper {figure.parameters.text}  counted {counted}  {parameters}")
            verdicts.append(parameters)
        error = self.cell_verdict(figure.derives_from)
        lines.append(self.cell_line(figure.derives_from, error))
        verdicts.extend([error] if error else [])
        return Printout([*lines, self.summary("fig1", verdicts)], verdicts)

    def figure_5(self) -> Printout:
        listing = "  ".join(f"{member} {position}" for member, position in self.reported.figure_5.items())
        return Printout(["fig5  ParaNO's median test sample, by position in the test split:", f"  {listing}"], [])

    def claims(self) -> Printout:
        lines, verdicts = ["claims  The headline numbers, from ParaNO's means and the baselines' printed values"], []
        width = max(map(len, self.reported.claims))
        for claim in self.reported.claims.values():
            printed = " / ".join(form.text for form in claim.printed)
            cell_verdicts = [self.cell_verdict(member) for member in claim.derives_from]
            if None in cell_verdicts:
                lines.append(f"  {claim.name:<{width}}  paper {printed}  no verdict without its cells' verdicts")
                continue
            means = {member: self.mean_and_std(member)[0] for member in claim.derives_from}
            result = outcome(claim, means, self.reported.baselines)
            verdict = against_paper(holds(claim, result), inherited_difference(cell_verdicts))
            rendered = " / ".join(form.render(result.value) for form in claim.printed)
            named = "".join(f" {word} {name}" for word, name in (("on", result.on), ("over", result.over)) if name)
            lines.append(f"  {claim.name:<{width}}  paper {printed}  records {rendered}{named}  {verdict}")
            verdicts.append(verdict)
        return Printout([*lines, self.summary("claims", verdicts)], verdicts)

    def _cell_verdict(self, member: str) -> Verdict | None:
        if not self.judged or set(self.seeds) != set(cell(member).seeds):
            return None
        entry = self.reported.entry(member)
        return against_paper(entry.printed.shows(*self.mean_and_std(member)), entry.known_difference)

    def mean_and_std(self, member: str) -> tuple[float, float]:
        """The records', in every mode: a scored seed is judged against its record, so a device's last digits, within
        the tolerance, cannot flip a verdict on the paper."""
        means = [score.record.test_mean for score in self.scores[member]]
        return statistics.fmean(means), statistics.stdev(means)

    def cell_line(self, member: str, verdict: Verdict | None) -> str:
        printed = self.reported.entry(member).printed
        if not self.judged:
            return f"{member:<{WIDTH}}  no paper verdict for checkpoints of one's own"
        if verdict is None:
            return f"{member:<{WIDTH}}  paper {printed.text}  no cell verdict from a subset of its seeds"
        recorded = printed.render(*self.mean_and_std(member))
        return f"{member:<{WIDTH}}  paper {printed.text:>13}  records {recorded:<13}  {verdict}"

    def seed_line(self, score: SeedScore) -> str:
        values = f"record {TABLE_UNITS * statistics.fmean(score.recorded):.4f}"
        if score.measured is not None:
            gap = "gap" if score.full_split else "largest gap"
            values = (f"{'' if score.full_split else f'first {len(score.measured)} samples: '}{values}  measured "
                      f"{TABLE_UNITS * statistics.fmean(score.measured):.4f}  {gap} {score.gap:.1e}")
            values += f"  beyond {self.tolerance:g}" if score.gap > self.tolerance else ""
        return f"  s{score.seed:<3} {values}"

    @staticmethod
    def summary(item: str, verdicts: Sequence[Verdict]) -> str:
        return f"{item}: {tally(verdicts)}" if verdicts else f"{item}: no paper verdict"
