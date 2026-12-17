"""The cards' tables list what the code publishes, each model and task with the shapes the code gives it."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import nl6
from paper import benchmarks
from paper.cells import CELLS
from parano import PRETRAINED

ROOT = Path(__file__).resolve().parent.parent
KEPT = {"last": "last epoch", "best_valid": "lowest validation error"}
COLUMN_BORDER = re.compile(r"(?<!\\)\|")  # an escaped pipe belongs to its cell


def table(document: str, first_header: str) -> list[dict[str, str]]:
    """The rows of the Markdown table whose first column is ``first_header``, keyed by header."""
    lines = (ROOT / document).read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {first_header} |"))
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in COLUMN_BORDER.split(line.strip("|"))])
    header, _, *body = rows
    return [dict(zip(header, row)) for row in body]


def grid_text(grid: tuple[int, ...]) -> str:
    return " × ".join(map(str, grid))


def test_the_model_card_lists_every_published_model_with_its_shapes_and_selection():
    rows = table("parano/MODEL_CARD.md", "Name")
    assert [row["Name"].strip("`") for row in rows] == list(PRETRAINED)
    for row in rows:
        cell = CELLS[row["Name"].strip("`")]
        shape = benchmarks.shape(cell.benchmark, cell.task)
        assert f"Tab. {cell.item.removeprefix('tab')}" in row["Paper"]
        assert row["Channels"] == f"{shape.in_channels} → {shape.out_channels}"
        assert row["Grid"] == grid_text(shape.grid)
        assert row["Weights kept"] == KEPT[cell.selection]


@pytest.mark.parametrize("document", ["nl6/README.md", "nl6/DATASET_CARD.md"])
def test_thenl6s_task_tables_list_every_task_on_its_grid(document):
    rows = table(document, "id")
    assert sorted(row["id"].strip("`") for row in rows) == sorted(nl6.TASKS)
    for row in rows:
        assert row["Grid"] == grid_text(nl6.task(row["id"].strip("`")).grid)
