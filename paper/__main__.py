"""Exits 0 when nothing differs, 1 when reproduce finds a value that differs, and 2 when a command cannot run as asked,
so a script reading the code never takes a failure for a difference."""

from __future__ import annotations

import argparse
import traceback
from pathlib import Path

from parano.pretrained import SEEDS
from paper import benchmarks, listing
from paper.cells import CELLS, ITEMS, cell
from paper.reproduce import ALL, Options, reproduce
from paper.reproduce.verdicts import check_strict_environment
from paper.tracking import WandbProject
from paper.train import progress_printer, summary, train_cell


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m paper", description="The paper's cells: list them, download "
                                     "their data, train them with the settings Tab. A1 prints, and reproduce what "
                                     "the paper prints from their published weights.")
    commands = parser.add_subparsers(dest="command", required=True)
    list_command = commands.add_parser("list", help="the items, cells and datasets, or one of them in detail")
    list_command.add_argument("target", nargs="?", choices=[*ITEMS, *CELLS, *benchmarks.BENCHMARKS], metavar="TARGET",
                              help="an item (tab1, ...), a cell (nl6/sqg, ...) or a benchmark")
    data = commands.add_parser("data", help="download a benchmark's pinned files and check their SHA-256")
    data.add_argument("benchmark", choices=sorted(benchmarks.BENCHMARKS))
    data.add_argument("--build", action="store_true", help="build The Well's files from The Well's own instead of "
                      "downloading them, then check them against the same pins")
    train = commands.add_parser("train", help="train a cell; each seed writes <out>/<benchmark>/<task>/s<seed>/ with "
                                "config.json, model.safetensors and record.json")
    train.add_argument("cell", choices=list(CELLS), metavar="CELL", help="<benchmark>/<task>, such as nl6/sqg")
    train.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    train.add_argument("--epochs", type=int, help="override the cell's epochs")
    train.add_argument("--out", type=Path, default=Path("runs"))
    train.add_argument("--device")
    train.add_argument("--wandb", metavar="PROJECT", help="log each seed to this wandb project from launch; a resumed "
                       "seed continues its wandb run")
    train.add_argument("--wandb-entity", metavar="ENTITY", help="the entity of the --wandb project (default: "
                       "wandb's own)")
    train.add_argument("--resume", action="store_true", help="continue each seed's saved run, or keep its record if "
                       "it has finished")
    add_reproduce(commands)
    return parser


def add_reproduce(commands) -> None:
    reproduce_command = commands.add_parser("reproduce", help="score the published weights against their records, and "
                                            "the records against the paper; exits 1 on any value that differs, and 2 "
                                            "when it cannot run as asked")
    reproduce_command.add_argument("targets", nargs="+", choices=[ALL, *ITEMS, *CELLS], metavar="TARGET",
                                   help=f"{ALL}, an item ({' '.join(ITEMS)}) or a cell (nl6/sqg, ...)")
    reproduce_command.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                                   help="a subset gives per-seed lines only")
    scored = reproduce_command.add_mutually_exclusive_group()
    scored.add_argument("--samples", type=int, metavar="N", help="score only the first N test samples of each seed, "
                        "each against its record")
    scored.add_argument("--records", action="store_true", help="run no model: compare the records with the paper")
    scored.add_argument("--checkpoints", type=Path, metavar="DIR", help="score the output of `paper train` against "
                        "its own records, with no paper verdict")
    reproduce_command.add_argument("--strict", action="store_true", help="the release gate: every seed within 1e-5 "
                                   "of its record, on CUDA with the locked torch")
    reproduce_command.add_argument("--device")


def main(argv: list[str] | None = None) -> int:
    command_line = parser()
    args = command_line.parse_args(argv)
    if args.command == "reproduce":
        return reproduce(args.targets, reproduce_options(command_line, args))
    if args.command == "list":
        print(listing.describe(args.target))
    elif args.command == "data":
        obtain_data(command_line, args)
    else:
        train_seeds(command_line, args)
    return 0


def reproduce_options(command_line: argparse.ArgumentParser, args: argparse.Namespace) -> Options:
    """Checked before anything is downloaded, so a refusal prints as a usage error rather than a traceback."""
    try:
        options = Options(tuple(args.seeds), args.samples, args.records, args.checkpoints, args.strict, args.device)
        if options.strict:
            check_strict_environment(options.scoring_device)
    except (ValueError, RuntimeError) as error:
        command_line.error(str(error))
    return options


def obtain_data(command_line: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.build:
        try:
            benchmarks.check_built_from_upstream(args.benchmark)
        except ValueError as error:
            command_line.error(str(error))
    obtain = benchmarks.build_benchmark if args.build else benchmarks.download_benchmark
    for path in obtain(args.benchmark):
        print(path)


def train_seeds(command_line: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.wandb_entity is not None and args.wandb is None:
        command_line.error("--wandb-entity names the entity of a --wandb project; give --wandb too.")
    if len(set(args.seeds)) < len(args.seeds):
        command_line.error(f"--seeds names each seed once; got {' '.join(map(str, args.seeds))}.")
    trained_cell = cell(args.cell)
    tracking = None if args.wandb is None else WandbProject(args.wandb, args.wandb_entity)
    trained = [train_cell(trained_cell, seed, out=args.out, device=args.device, epochs=args.epochs,
                          on_epoch=progress_printer(trained_cell, seed), resume=args.resume, tracking=tracking)
               for seed in args.seeds]
    print(summary(trained_cell, trained))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(2) from None
