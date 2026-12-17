"""The paper's items and the cells they are measured from. A cell is named ``<benchmark>/<task>``, as its published
weights are."""

from __future__ import annotations

from paper.cells import geo_pde, nl6, the_well
from paper.cells.cell import TABLES, Cell

CELLS: dict[str, Cell] = {cell.id: cell for cell in (*geo_pde.CELLS, *the_well.CELLS, *nl6.CELLS)}
FIGURE_1_CELL = "geo_pde/navier_stokes"

ITEMS = {
    "tab1": "Tab. 1: ParaNO on the Geo-PDE benchmarks, at the last epoch",
    "tab2": "Tab. 2: ParaNO on The Well, at the epoch with the lowest validation error",
    "tab3": "Tab. 3: ParaNO on TheNL6, at the epoch with the lowest validation error",
    "fig1": "Fig. 1: ParaNO's parameter count and Navier-Stokes error",
    "fig5": "Fig. 5: each task's median test sample, by position in the test split",
    "claims": "The headline numbers, from ParaNO's recorded means and the baselines' printed values",
}


def cell(name: str) -> Cell:
    if name not in CELLS:
        raise ValueError(f"No cell is named {name!r}; the cells are {', '.join(CELLS)}.")
    return CELLS[name]


def cells_of(item: str) -> tuple[Cell, ...]:
    """The cells an item measures. Fig. 5 lists sample positions and measures none."""
    if item in TABLES.values():
        return tuple(cell for cell in CELLS.values() if cell.item == item)
    if item == "fig1":
        return (CELLS[FIGURE_1_CELL],)
    if item == "fig5":
        return ()
    if item == "claims":
        return cells_of("fig1") + cells_of("tab2") + cells_of("tab3")
    raise ValueError(f"No item is named {item!r}; the items are {', '.join(ITEMS)}.")
