"""``python -m paper reproduce``: scores each cell its targets need once, prints every target, and exits 1 on any
value that differs from the paper or any seed beyond its tolerance, and 2 when it cannot run as asked."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from parano.checkpoint import CONFIG_FILE, WEIGHTS_FILE
from parano.pretrained import SEEDS
from paper import benchmarks
from paper.cells import CELLS, ITEMS, Cell, cell, cells_of
from paper.records import RECORD_FILE
from paper.reported import read_reported
from paper.reproduce import downloads
from paper.reproduce.report import Report
from paper.reproduce.scoring import SeedScore, recorded_seed, score_seed
from paper.reproduce.verdicts import PORTABLE_TOLERANCE, STRICT_TOLERANCE, check_strict_environment

ALL = "all"


@dataclass(frozen=True)
class Options:
    """At most one of ``samples``, ``records`` and ``checkpoints`` chooses what is scored; without them, the full test
    split of each published seed."""

    seeds: tuple[int, ...] = SEEDS
    samples: int | None = None
    records: bool = False
    checkpoints: Path | None = None
    strict: bool = False
    device: str | None = None

    def __post_init__(self) -> None:
        if (self.samples is not None) + self.records + (self.checkpoints is not None) > 1:
            raise ValueError("Choose at most one of --samples, --records and --checkpoints.")
        if self.samples is not None and self.samples < 1:
            raise ValueError(f"--samples takes a positive count; got {self.samples}.")
        if self.strict and (self.samples is not None or self.records or self.checkpoints is not None):
            raise ValueError("--strict judges each published seed's full test split, so it takes none of --samples, "
                             "--records and --checkpoints.")
        if len(set(self.seeds)) < len(self.seeds):
            raise ValueError(f"--seeds names each seed once; got {' '.join(map(str, self.seeds))}.")
        unpublished = [seed for seed in self.seeds if seed not in SEEDS]
        if unpublished and self.checkpoints is None:
            raise ValueError(f"Weights are published for seeds {' '.join(map(str, SEEDS))} only; got "
                             f"{' '.join(map(str, unpublished))}.")

    @property
    def tolerance(self) -> float:
        return STRICT_TOLERANCE if self.strict else PORTABLE_TOLERANCE

    @property
    def scoring_device(self) -> torch.device:
        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))


def reproduce(targets: Sequence[str], options: Options = Options()) -> int:
    targets = expand(targets)
    cells = needed_cells(targets)
    device = options.scoring_device
    if options.strict:
        check_strict_environment(device)
    print(downloads.describe(downloads.needed(cells, options.seeds, model_files=model_files(options),
                                              data=not options.records)))
    print(f"Device {describe_device(device)}, torch {torch.__version__}, IEEE fp32")
    with ieee_fp32():
        scores = {member.id: score_cell(member, options, device) for member in cells}
    report = Report(read_reported(), scores, seeds=options.seeds, judged=options.checkpoints is None,
                    setting=setting(options, device), tolerance=options.tolerance)
    printouts = [report.item(target) for target in targets]
    for printout in printouts:
        print("\n".join(printout.lines))
    beyond = [score for seeds in scores.values() for score in seeds
              if score.gap is not None and score.gap > options.tolerance]
    if beyond:
        print(f"Beyond the tolerance {options.tolerance:g}: {', '.join(f'{s.cell} s{s.seed}' for s in beyond)}")
    return int(bool(beyond) or any(verdict.fails for printout in printouts for verdict in printout.verdicts))


def expand(targets: Sequence[str]) -> list[str]:
    expanded: list[str] = []
    for target in targets:
        for name in ITEMS if target == ALL else (target,):
            if name not in ITEMS and name not in CELLS:
                raise ValueError(f"Nothing is named {name!r}: reproduce takes {ALL}, an item ({', '.join(ITEMS)}) "
                                 f"or a cell ({', '.join(CELLS)}).")
            expanded.extend([name] if name not in expanded else [])
    return expanded


def needed_cells(targets: Sequence[str]) -> list[Cell]:
    cells: dict[str, Cell] = {}
    for target in targets:
        for member in (cell(target),) if target in CELLS else cells_of(target):
            cells.setdefault(member.id, member)
    return list(cells.values())


def model_files(options: Options) -> tuple[str, ...]:
    if options.checkpoints is not None:
        return ()
    return (CONFIG_FILE, RECORD_FILE) if options.records else (CONFIG_FILE, WEIGHTS_FILE, RECORD_FILE)


def score_cell(member: Cell, options: Options, device: torch.device) -> tuple[SeedScore, ...]:
    """The test split is read once for all of a cell's seeds."""
    if options.records:
        return tuple(recorded_seed(member, seed) for seed in options.seeds)
    test = benchmarks.load(member.benchmark, member.task, "test")
    return tuple(score_seed(member, seed, test, samples=options.samples, device=device,
                            checkpoints=options.checkpoints) for seed in options.seeds)


@contextlib.contextmanager
def ieee_fp32() -> Iterator[None]:
    """Records hold IEEE fp32 scores, whatever the process had set fp32 matmuls to."""
    backends = (torch.backends, torch.backends.cuda.matmul, torch.backends.mkldnn.matmul)
    before = [backend.fp32_precision for backend in backends]
    for backend in backends:
        backend.fp32_precision = "ieee"
    try:
        yield
    finally:
        for backend, precision in zip(backends, before):
            backend.fp32_precision = precision


def describe_device(device: torch.device) -> str:
    return f"{device} ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else str(device)


def setting(options: Options, device: torch.device) -> str:
    if options.records:
        return "from the records"
    scored = f"IEEE fp32 on {describe_device(device)}"
    if options.checkpoints is not None:
        return f"checkpoints in {options.checkpoints}, {scored}"
    if options.samples:
        return f"first {options.samples} test samples scored in {scored}"
    return scored
