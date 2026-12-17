"""``reported.toml`` read back, and reproduce's verdicts on synthetic records served by the fake hub. Every expected
value comes from ``reported.toml`` itself."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict

import pytest

from parano.checkpoint import CONFIG_FILE, FORMAT, NORMALIZERS
from paper import benchmarks, records
from paper.cells import CELLS, ITEMS, cells_of
from paper.listing import parameters
from paper.models import config_for
from paper.records import CheckpointRecord
from paper.reported import TABLES, read_reported
from paper.reproduce import Options, reproduce
from paper.reproduce.claims import holds, outcome
from paper.reproduce.report import Report
from paper.reproduce.scoring import SeedScore
from paper.reproduce.verdicts import MATCHES, PORTABLE_TOLERANCE

REPORTED = read_reported()
SPREAD = (-1, 0, 1)  # seeds at mean - std, mean and mean + std have the printed mean and sample std exactly
SAMPLES = 4
SHIFT = 1.1
JUDGED = [item for item in ITEMS if item != "fig5"]


def printed_means() -> dict[str, float]:
    return {cell: entry.printed.absolute for entries in REPORTED.tables.values() for cell, entry in entries.items()}


def marked() -> dict[str, str]:
    return {cell: entry.known_difference for entries in REPORTED.tables.values() for cell, entry in entries.items()
            if entry.known_difference}


def every_printed_number():
    yield from (entry.printed for entries in REPORTED.tables.values() for entry in entries.values())
    yield from (printed for column in REPORTED.baselines.values() for printed in column.values())
    yield from (printed for claim in REPORTED.claims.values() for printed in claim.printed)
    yield REPORTED.figure_1.parameters


def test_every_claim_recomputed_from_the_printed_values_gives_its_printed_forms():
    means = printed_means()
    for claim in REPORTED.claims.values():
        assert holds(claim, outcome(claim, means, REPORTED.baselines)), claim.name


@pytest.mark.parametrize("number", list(every_printed_number()), ids=lambda number: number.text)
def test_a_printed_number_shows_its_own_value_and_not_one_last_digit_away(number):
    std = None if number.std is None else number.std * number.scale
    last_digit = 10.0 ** -number.digits * number.scale
    assert number.shows(number.absolute, std)
    assert not number.shows(number.absolute + last_digit, std)


def test_each_table_holds_its_items_cells_and_every_other_entry_names_a_cell():
    for item in TABLES:
        assert list(REPORTED.tables[item]) == [cell.id for cell in cells_of(item)]
    assert [REPORTED.figure_1.derives_from] == [cell.id for cell in cells_of("fig1")]
    derived = {cell for claim in REPORTED.claims.values() for cell in claim.derives_from}
    assert derived == {cell.id for cell in cells_of("claims")}
    assert set(REPORTED.figure_5) | set(REPORTED.baselines) <= set(CELLS)


def publish_records(root, factor) -> None:
    """Every published seed's config.json and record.json. A cell's seeds score the printed mean and std, times
    ``factor(cell)``."""
    for cell_id, mean in printed_means().items():
        cell, printed = CELLS[cell_id], REPORTED.entry(cell_id).printed
        epochs, validated = cell.recipe.epochs, cell.selection == "best_valid"
        config = config_for(cell, benchmarks.shape(cell.benchmark, cell.task))
        header = {"format": FORMAT, "config": config.to_dict(),
                  "normalizers": {side: getattr(cell.normalizers, side) is not None for side in NORMALIZERS}}
        for seed, spread in zip(cell.seeds, SPREAD):
            folder = root / cell_id / f"s{seed}"
            folder.mkdir(parents=True)
            (folder / CONFIG_FILE).write_text(json.dumps(header))
            error = factor(cell_id) * (mean + spread * printed.std * printed.scale)
            record = records.record_for(cell, seed, selected_epoch=epochs, recipe=cell.recipe, errors=[error] * SAMPLES,
                                        parameters=parameters(cell), training_precision="fp32",
                                        scored_on=records.scored_on("cpu"), train_losses=[1.0] * epochs,
                                        valid_errors=[1.0] * epochs if validated else None)
            records.write(record, folder / records.RECORD_FILE)


def verdicts(output: str) -> dict[str, list[str]]:
    """The verdict closing each line that names a cell, a claim or Fig. 1's parameters, by that name."""
    names, found = {*CELLS, *REPORTED.claims, "parameters"}, defaultdict(list)
    for line in output.splitlines():
        if line.split() and line.split()[0] in names:
            found[line.split()[0]].append(line.rsplit("  ", 1)[1])
    return found


def test_records_that_print_as_the_paper_match_everywhere(hub, capsys):
    publish_records(hub, lambda cell: 1.0)
    assert reproduce(JUDGED, Options(records=True)) == 0
    found = verdicts(capsys.readouterr().out)
    assert set(found) == {*(cell.id for item in JUDGED for cell in cells_of(item)), *REPORTED.claims, "parameters"}
    assert all(verdict == "matches" for lines in found.values() for verdict in lines)


def test_cells_off_the_paper_differ_unless_marked_and_exit_1(hub, capsys):
    publish_records(hub, lambda cell: SHIFT)
    assert reproduce(JUDGED, Options(records=True)) == 1
    found = verdicts(capsys.readouterr().out)
    for cell in printed_means():
        expected = f"known difference: {marked()[cell]}" if cell in marked() else "differs"
        assert set(found[cell]) == {expected}
    assert found["parameters"] == ["matches"]


def test_a_known_difference_reaches_exactly_what_derives_from_its_cell(hub, capsys):
    publish_records(hub, lambda cell: SHIFT if cell in marked() else 1.0)
    assert reproduce(JUDGED, Options(records=True)) == 0
    found = verdicts(capsys.readouterr().out)
    derived = {claim.name: next(marked()[cell] for cell in claim.derives_from if cell in marked())
               for claim in REPORTED.claims.values() if set(claim.derives_from) & set(marked())}
    reasons = {**marked(), **derived}
    for name, lines in found.items():
        assert set(lines) == {f"known difference: {reasons[name]}" if name in reasons else "matches"}, name


@pytest.mark.parametrize("cell_id", list(printed_means()))
def test_seeds_scored_within_their_tolerance_cannot_flip_a_verdict_on_the_paper(cell_id):
    """Records just below a rounding edge print as the paper; their seeds, scored a little above them but within the
    tolerance, would print otherwise."""
    cell, printed = CELLS[cell_id], REPORTED.entry(cell_id).printed
    half_digit = 0.5 * 10.0**-printed.digits * printed.scale
    edge = printed.absolute + half_digit
    recorded_mean = edge - min(edge * PORTABLE_TOLERANCE / 4, half_digit / 2)
    scores = []
    for seed, spread in zip(cell.seeds, SPREAD):
        errors = (recorded_mean + spread * printed.std * printed.scale,) * SAMPLES
        record = CheckpointRecord(cell=cell_id, seed=seed, selection=cell.selection,
                                  selected_epoch=cell.recipe.epochs, recipe=cell.recipe, test_errors=errors,
                                  parameters=0, training_precision="fp32", scored_on={}, history=())
        measured = tuple(error * (1 + PORTABLE_TOLERANCE / 2) for error in errors)
        scores.append(SeedScore(cell_id, seed, record, measured, 0))
    measured_means = [statistics.fmean(score.measured) for score in scores]
    assert not printed.shows(statistics.fmean(measured_means), statistics.stdev(measured_means))
    report = Report(REPORTED, {cell_id: scores}, seeds=cell.seeds, judged=True, setting="",
                    tolerance=PORTABLE_TOLERANCE)
    assert all(score.gap < PORTABLE_TOLERANCE for score in scores)
    assert [verdict.kind for verdict in report.item(cell_id).verdicts] == [MATCHES]


def test_fig5_lists_the_reported_positions_and_reads_nothing(capsys):
    assert reproduce(["fig5"]) == 0
    listing = capsys.readouterr().out.splitlines()[-1].split()
    assert dict(zip(listing[::2], map(int, listing[1::2]))) == REPORTED.figure_5
