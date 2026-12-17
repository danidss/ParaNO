"""The text ``paper list`` prints. Plain ASCII, since a Windows console may not encode more. Parameter counts come
from models built on the meta device, so listing downloads and allocates nothing."""

from __future__ import annotations

import torch

from parano import count_parameters
from parano.config import LINEAR_MODE_FRACTION
from paper import benchmarks
from paper.cells import CELLS, ITEMS, Cell, cells_of
from paper.models import build

SELECTIONS = {"best_valid": "the epoch with the lowest validation error", "last": "the last epoch"}


def describe(target: str | None = None) -> str:
    if target is None:
        return overview()
    if target in ITEMS:
        return describe_item(target)
    if target in CELLS:
        return describe_cell(CELLS[target])
    if target in benchmarks.BENCHMARKS:
        return describe_benchmark(target)
    raise ValueError(f"Nothing is named {target!r}: list takes an item ({', '.join(ITEMS)}), a cell "
                     f"({', '.join(CELLS)}) or a benchmark ({', '.join(benchmarks.BENCHMARKS)}).")


def overview() -> str:
    items = [describe_item(item) for item in ITEMS]
    column = 2 + max(len(name) for name in CELLS)
    cells = [f"  {cell.id:<{column}}{cell.item}  width {cell.width}, {parameters(cell) / 1e6:.2f}M parameters, "
             f"{SELECTIONS[cell.selection]}" for cell in CELLS.values()]
    datasets = [describe_benchmark(name) for name in benchmarks.BENCHMARKS]
    return "\n".join(["Items", *items, "", "Cells", *cells, "", "Datasets", *datasets])


def describe_item(item: str) -> str:
    cells = " ".join(cell.id for cell in cells_of(item)) or "none"
    return f"  {item:<8}{ITEMS[item]}\n          cells: {cells}"


def describe_cell(cell: Cell) -> str:
    """The rows of Tab. A1, then what the paper states elsewhere about the cell."""
    model = build_on_meta(cell)
    config, recipe = model.config, cell.recipe
    rows = {
        "Layers": config.depth,
        "Width": config.width,
        "Parameters (M)": f"{count_parameters(model) / 1e6:.2f}",
        "Rank (linear / paraproduct)": f"{config.linear_rank}/{config.rank}",
        "Paraproduct modes": percent(cell.mode_fraction),
        "Linear modes": percent(LINEAR_MODE_FRACTION),
        "Time embedding": "sinusoidal" if config.time_steps else "-",
        "Epochs": recipe.epochs,
        "Batch size": recipe.batch_size,
        "Peak LR (x1e-3)": f"{recipe.lr * 1e3:g}",
        "Weight decay": f"{recipe.weight_decay:g}",
        "Branch calibration": "yes" if recipe.calibrate else "no",
        "Grid coordinates": "yes" if cell.grid_coordinates else "no",
        "Normalisers (input / output)": f"{cell.normalizers.input or '-'} / {cell.normalizers.output or '-'}",
        "Inverse FFT": cell.inverse_fft,
        "Selection": SELECTIONS[cell.selection],
        "Seeds": " ".join(map(str, cell.seeds)),
    }
    return "\n".join([f"{cell.id} ({cell.item})", *(f"  {name:<30}{value}" for name, value in rows.items())])


def describe_benchmark(name: str) -> str:
    module = benchmarks.benchmark(name)
    lines = [f"  {name:<10}{module.TITLE}: {module.REPOSITORY} (revision {module.REVISION}), licence {module.LICENSE}"]
    for task in module.TASKS:
        shape, sizes = benchmarks.shape(name, task), benchmarks.sizes(name, task)
        grid = "x".join(map(str, shape.grid))
        lines.append(f"    {task:<16}{grid:<10}{' / '.join(f'{size} {split}' for split, size in sizes.items())}")
    return "\n".join(lines)


def build_on_meta(cell: Cell):
    with torch.device("meta"):
        return build(cell, benchmarks.shape(cell.benchmark, cell.task))


def parameters(cell: Cell) -> int:
    return count_parameters(build_on_meta(cell))


def percent(fraction: float) -> str:
    return f"{100 * fraction:g}%"
