"""reproduce on a published checkpoint served by the fake hub, and what it judges with: a seed's gap, the strict gate's
environment and the files each mode reads; and the exit code of a command that cannot run as asked. A record's own
errors are the reference a scored seed must meet."""

from __future__ import annotations

import dataclasses
import runpy
import statistics
import sys
from pathlib import Path

import huggingface_hub.constants
import pytest
import torch

from parano.checkpoint import CONFIG_FILE, WEIGHTS_FILE
from parano.pretrained import REPOSITORY, SEEDS
import paper.reproduce
from paper import benchmarks, records
from paper.__main__ import main
from paper.cells import CELLS
from paper.records import RECORD_FILE, CheckpointRecord
from paper.reproduce import Options, downloads, model_files, reproduce
from paper.reproduce.downloads import hosted_bytes
from paper.reproduce.scoring import SeedScore
from paper.reproduce.verdicts import PORTABLE_TOLERANCE, check_strict_environment, locked_cuda_torch

SEED = SEEDS[0]


@pytest.fixture
def cell(published, monkeypatch):
    """The published checkpoint's cell, named as the cell it stands for."""
    trained, _ = published
    monkeypatch.setitem(CELLS, trained.id, trained)
    return trained


def seed_lines(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.strip().startswith(f"s{SEED} ")]


def model_sizes(output: str) -> str:
    """The model repository's part of the size line, which also names each dataset repository."""
    return next(part for part in output.splitlines()[0].split("; ") if f"{REPOSITORY}: " in part)


@pytest.mark.parametrize("samples", [None, 2])
def test_a_published_seed_scores_within_its_record(cell, samples, capsys):
    assert reproduce([cell.id], Options(seeds=(SEED,), samples=samples, device="cpu")) == 0
    (line,) = seed_lines(capsys.readouterr().out)
    assert ("first 2 samples" in line) == (samples == 2) and "beyond" not in line


@pytest.mark.parametrize("samples", [None, 1])
def test_a_record_its_weights_no_longer_score_fails_the_run(cell, published, samples, capsys):
    path = published[1] / RECORD_FILE
    record = records.read(path)
    moved = tuple(error * (1 + 10 * PORTABLE_TOLERANCE) for error in record.test_errors)
    records.write(dataclasses.replace(record, test_errors=moved), path)
    assert reproduce([cell.id], Options(seeds=(SEED,), samples=samples, device="cpu")) == 1
    output = capsys.readouterr().out
    assert "beyond" in seed_lines(output)[0] and f"{cell.id} s{SEED}" in output.splitlines()[-1]


def test_a_full_split_compares_means_and_first_samples_compare_each_sample():
    generator = torch.Generator().manual_seed(0)
    recorded = (1 + torch.rand(6, generator=generator, dtype=torch.float64)).tolist()
    measured = [error * (1 + 1e-3 * noise) for error, noise in zip(recorded, torch.randn(6, generator=generator))]
    record = CheckpointRecord("nl6/dno", SEED, "best_valid", 1, CELLS["nl6/dno"].recipe, tuple(recorded), 0, "fp32",
                              {}, ())
    full, first = SeedScore("nl6/dno", SEED, record, tuple(measured), 0), SeedScore("nl6/dno", SEED, record,
                                                                                    tuple(measured[:3]), 0)
    assert full.gap == abs(statistics.fmean(measured) - statistics.fmean(recorded)) / statistics.fmean(recorded)
    assert first.gap == max(abs(m - r) / r for m, r in zip(measured[:3], recorded[:3]))


def test_the_strict_gate_refuses_a_cpu_and_every_torch_but_the_locks_cuda_build(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="CUDA"):
        check_strict_environment(torch.device("cpu"))
    real = locked_cuda_torch()
    assert real and all("+cu" in version for version in real)
    lock = tmp_path / "uv.lock"
    builds = ("2.0.0", "2.0.0+cpu", "2.0.0+cu126")
    lock.write_text("".join(f'[[package]]\nname = "torch"\nversion = "{build}"\n' for build in builds))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for build in builds:
        monkeypatch.setattr(torch, "__version__", build)
        if "+cu" in build:
            check_strict_environment(torch.device("cuda"), lock)
        else:
            with pytest.raises(RuntimeError, match="CUDA build"):
                check_strict_environment(torch.device("cuda"), lock)


@pytest.mark.parametrize("partial", [["--records"], ["--samples", "1"], ["--checkpoints", "runs"]])
def test_strict_refuses_anything_but_the_full_published_splits(partial):
    with pytest.raises(SystemExit):
        main(["reproduce", "tab1", "--strict", *partial])


@pytest.mark.parametrize("arguments", [
    ["reproduce", "tab9"],
    ["reproduce", "tab1", "--seeds", "42", "42"],
    ["reproduce", "tab1", "--seeds", "7"],
    ["reproduce", "tab1", "--strict", "--device", "cpu"],
    ["train", "nl6/sqg", "--seeds", "2", "2"],
])
def test_a_command_that_cannot_run_as_asked_exits_2_before_anything_runs(arguments, capsys):
    with pytest.raises(SystemExit) as exited:
        main(arguments)
    assert exited.value.code == 2 and "error: " in capsys.readouterr().err


def test_a_command_that_fails_while_running_exits_2_with_its_traceback(monkeypatch, capsys):
    def fail():
        raise RuntimeError("failed while running")

    monkeypatch.setattr(paper.reproduce, "read_reported", fail)
    monkeypatch.setattr(sys, "argv", ["python -m paper", "reproduce", "fig5"])
    monkeypatch.delitem(sys.modules, "paper.__main__")  # runpy warns when the module it runs is already imported
    with pytest.raises(SystemExit) as exited:
        runpy.run_module("paper", run_name="__main__")
    error = capsys.readouterr().err
    assert exited.value.code == 2 and "Traceback" in error and "RuntimeError: failed while running" in error


@pytest.mark.parametrize("options, weights, data", [
    (Options(), (CONFIG_FILE, WEIGHTS_FILE, RECORD_FILE), True),
    (Options(records=True), (CONFIG_FILE, RECORD_FILE), False),
    (Options(checkpoints=Path("runs")), (), True),
])
def test_each_mode_downloads_only_what_it_reads(options, weights, data):
    files = downloads.needed(CELLS.values(), options.seeds, model_files=model_files(options), data=not options.records)
    model = [path for repository, paths in files.items() if repository.kind == "model" for path in paths]
    assert sorted(model) == sorted(f"{name}/s{seed}/{file}" for name in CELLS for seed in options.seeds
                                   for file in weights)
    read = {path for repository, paths in files.items() if repository.kind == "dataset" for path in paths}
    assert read == ({path for member in CELLS.values()
                     for path in benchmarks.files(member.benchmark, member.task, "test")} if data else set())


def test_the_download_size_is_what_the_hub_serves(cell, hub, capsys):
    assert reproduce([cell.id], Options(seeds=(SEED,), device="cpu")) == 0
    served = sum((hub / cell.id / f"s{SEED}" / file).stat().st_size for file in (CONFIG_FILE, WEIGHTS_FILE,
                                                                                    RECORD_FILE))
    assert f"3 to fetch ({downloads.readable(served)})" in model_sizes(capsys.readouterr().out)


def test_offline_the_size_line_says_so_and_the_run_still_scores(cell, monkeypatch, capsys):
    monkeypatch.setattr(downloads, "hosted_bytes", hosted_bytes)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    assert reproduce([cell.id], Options(seeds=(SEED,), device="cpu")) == 0
    output = capsys.readouterr().out
    assert "the hub cannot list them" in model_sizes(output) and len(seed_lines(output)) == 1


def test_a_data_file_on_disk_is_sized_there_and_never_asked_of_the_hub(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_DATA", str(tmp_path))
    monkeypatch.setattr(downloads, "hosted_bytes", lambda *listed: pytest.fail("the hub was asked"))
    darcy = CELLS["geo_pde/darcy"]
    (path,) = benchmarks.files(darcy.benchmark, darcy.task, "test")
    local = benchmarks.local_folder(darcy.benchmark) / path
    local.parent.mkdir(parents=True)
    local.write_bytes(bytes(2_500_000))
    line = downloads.describe(downloads.needed([darcy], (SEED,), model_files=(), data=True))
    assert f"1 on disk ({downloads.readable(local.stat().st_size)})" in line and "to fetch" not in line
