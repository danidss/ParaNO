"""The README's journeys through the published files, as a reader runs them after `pip install parano nl6`, with no
token. Every TheNL6 split is cut to its first two samples, so that a CPU runner on each system finishes in minutes.
Only the published workflow runs this folder, since it needs the network; a bare pytest at the root skips hidden
folders."""

from __future__ import annotations

import dataclasses
import math
import runpy
from pathlib import Path

import pytest

import nl6

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
SAMPLES = 2


@pytest.fixture(autouse=True)
def first_samples_of_every_split(monkeypatch):
    read_whole_split = nl6.Benchmark.read

    def read_first_samples(benchmark, split):
        whole = read_whole_split(benchmark, split)
        return dataclasses.replace(whole, indices=whole.indices[:SAMPLES], attempts=whole.attempts[:SAMPLES],
                                   arrays={name: array[:SAMPLES] for name, array in whole.arrays.items()})

    monkeypatch.setattr(nl6.Benchmark, "read", read_first_samples)


def printed_lines_of_example(name: str, capsys) -> list[str]:
    runpy.run_path(str(EXAMPLES / name), run_name="__main__")
    return capsys.readouterr().out.splitlines()


def is_an_error(printed: str) -> bool:
    error = float(printed)
    return math.isfinite(error) and error > 0


def test_score_published_model__scores_the_published_weights(capsys):
    (error,) = printed_lines_of_example("score_published_model.py", capsys)
    assert is_an_error(error)


def test_use_thenl6__scores_persistence_on_the_published_test_split(capsys):
    *_, score = printed_lines_of_example("use_thenl6.py", capsys)
    assert is_an_error(score)
