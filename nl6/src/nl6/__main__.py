from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from . import checks, tasks
from .build import build, write_reports


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nl6", description="The NL6 tasks: list them, build a task's split files by "
                                     "the published recipe, and run the validation checks.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the tasks")
    build_command = commands.add_parser("build", help="generate a task's samples by the published recipe and write "
                                        "<out>/<task>/{train,valid,test}.h5")
    build_command.add_argument("task", choices=sorted(tasks.TASKS))
    build_command.add_argument("--out", required=True)
    build_command.add_argument("--device")
    verify = commands.add_parser("verify", help="run a task's validation checks on its first freshly generated samples, "
                                 "writing nothing")
    verify.add_argument("task", choices=sorted(tasks.TASKS))
    verify.add_argument("--samples", type=int, default=8)
    check = commands.add_parser("check", help="run the validation checks on a built task folder and write "
                                "<folder>/checks/{train_valid,test}.h5")
    check.add_argument("folder")
    for command in (verify, check):
        command.add_argument("--device")
        command.add_argument("--batch-size", type=int)
        command.add_argument("--summary", help="also write the summary as JSON to this path")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Exits as diff does, so a script can tell a failed check from a failed run: 0 when no check failed, 1 when one
    did, 2 when the command could not run as asked. An error while running keeps its traceback and exits 2 as well, so
    that 1 means only a failed check."""
    args = parser().parse_args(argv)
    try:
        return run_command(args)
    except Exception:
        traceback.print_exc()
        return 2


def run_command(args: argparse.Namespace) -> int:
    if args.command == "list":
        for task in tasks.TASKS.values():
            print(f"{task.name:<6}{task.kind:<10}{task.grid[0]}x{task.grid[1]:<6}{task.title}")
        return 0
    if args.command == "build":
        print(build(args.task, args.out, device=args.device))
        return 0
    if args.command == "verify":
        summary = checks.verify(args.task, samples=args.samples, device=args.device, batch_size=args.batch_size)
        reports = [summary]
    else:
        summary = write_reports(args.folder, device=args.device, batch_size=args.batch_size)
        reports = list(summary.values())
    text = json.dumps(summary, indent=2, default=float)
    print(text)
    if args.summary:
        Path(args.summary).write_text(text)
    return 1 if any(report["failed"] for report in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
