"""``paper train --wandb`` against a fake wandb, injected as the module, that keeps every run's logged steps as wandb's
service would; no test reaches the network. The reference is the record ``train_cell`` wrote."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
import types
from pathlib import Path

import pytest

import paper
from paper.__main__ import main
from paper.cells import CELLS
from paper.tracking import RUN_ID_FILE, WandbProject
from paper.train import checkpoint_folder, train_cell

REPOSITORY = Path(paper.__file__).parent.parent
PROJECT = WandbProject("project")


class Killed(Exception):
    """A job stopped by its time limit."""


def stop(*arguments) -> None:
    raise Killed


class FakeRun:
    """A resumed run starts one step past the last it logged, as wandb's does."""

    def __init__(self, service: FakeWandb, run_id: str, fields: dict) -> None:
        self.id, self.fields = run_id, fields
        self.logged = service.logged.setdefault(run_id, [])
        self.starting_step = self.next_step
        self.summary, self.artifacts, self.exit_code = {}, [], None

    def log(self, values: dict, step: int | None = None, commit: bool | None = None) -> None:
        self.logged.append((self.next_step if step is None else step, values))

    @property
    def next_step(self) -> int:
        return max((step for step, _ in self.logged), default=-1) + 1

    def log_artifact(self, artifact) -> None:
        self.artifacts.append(artifact)

    def finish(self, exit_code: int = 0) -> None:
        self.exit_code = exit_code


class FakeWandb(types.ModuleType):
    @dataclasses.dataclass
    class Table:
        columns: list
        data: list

    class Artifact:
        def __init__(self, name: str, type: str) -> None:
            self.name, self.type, self.files = name, type, []

        def add_file(self, path: str) -> None:
            self.files.append(Path(path).read_bytes())

    def __init__(self) -> None:
        super().__init__("wandb")
        self.runs: list[FakeRun] = []
        self.logged: dict[str, list] = {}

    def init(self, *, id: str | None = None, **fields) -> FakeRun:
        self.runs.append(FakeRun(self, id or f"run{len(self.logged)}", fields))
        return self.runs[-1]


@pytest.fixture
def wandb(monkeypatch):
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    return fake


@pytest.fixture
def no_wandb(monkeypatch):
    """Any import of wandb fails."""
    monkeypatch.setitem(sys.modules, "wandb", None)


def epochs_logged(run: FakeRun) -> list[tuple[int, dict]]:
    return [(step, values) for step, values in run.logged if "train_loss" in values]


def as_history(logged: list[tuple[int, dict]]) -> list[dict]:
    return [{name: values[name] for name in ("epoch", "train_loss", "valid_error") if name in values}
            for _, values in logged]


def test_a_tracked_run_logs_its_settings_each_epoch_at_its_step_and_its_record(tmp_path, tiny_cell, tiny_models,
                                                                                synthetic_benchmarks, wandb):
    cell = tiny_cell("nl6/dno")
    record = train_cell(cell, 1, out=tmp_path, device="cpu", epochs=2, tracking=PROJECT)

    (run,) = wandb.runs
    config = run.fields["config"]
    assert (run.fields["project"], run.fields["entity"], run.fields["group"]) == (PROJECT.name, None, cell.id)
    assert {name: config[name] for name in ("cell", "seed", "recipe")} == {
        "cell": record.cell, "seed": record.seed, "recipe": dataclasses.asdict(record.recipe)}
    assert {name: config[name] for name in ("width", "mode_fraction", "inverse_fft")} == {
        name: getattr(cell, name) for name in ("width", "mode_fraction", "inverse_fft")}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPOSITORY, capture_output=True, text=True)
    assert (config["commit"], config["device"]) == (head.stdout.strip() or None, "cpu")

    assert [step for step, _ in epochs_logged(run)] == [entry["epoch"] for entry in record.history]
    assert as_history(epochs_logged(run)) == list(record.history)
    assert run.summary["selected_epoch"] == record.selected_epoch
    assert run.summary["test/mean_error"] == record.test_mean
    (table,) = [values["test/errors"] for _, values in run.logged if "test/errors" in values]
    assert [tuple(row) for row in table.data] == list(enumerate(record.test_errors))

    folder = checkpoint_folder(tmp_path, cell, 1)
    (model,) = run.artifacts
    assert model.type == "model"
    assert sorted(model.files) == sorted(file.read_bytes() for file in folder.iterdir())
    assert run.exit_code == 0 and not (folder / RUN_ID_FILE).exists()


def test_a_resumed_run_continues_its_wandb_run_and_logs_each_epoch_once(tmp_path, tiny_cell, tiny_models,
                                                                         synthetic_benchmarks, wandb):
    cell = tiny_cell("nl6/ks")

    def killed_once_after_logging_epoch_2(entry, model):
        if entry.epoch == 2 and len(wandb.runs) == 1:
            stop()

    with pytest.raises(Killed):
        train_cell(cell, 1, out=tmp_path, device="cpu", epochs=3, on_epoch=killed_once_after_logging_epoch_2,
                   tracking=PROJECT)
    (stopped,) = wandb.runs
    assert [step for step, _ in epochs_logged(stopped)] == [1, 2]
    assert stopped.exit_code == 1

    record = train_cell(cell, 1, out=tmp_path, device="cpu", epochs=3, on_epoch=killed_once_after_logging_epoch_2,
                        resume=True, tracking=PROJECT)
    resumed = wandb.runs[-1]
    assert resumed.id == stopped.id
    assert as_history(epochs_logged(resumed)) == list(record.history)
    assert resumed.exit_code == 0 and not (checkpoint_folder(tmp_path, cell, 1) / RUN_ID_FILE).exists()


def test_a_record_its_wandb_run_did_not_log_is_logged_to_that_run_on_resume(tmp_path, tiny_cell, tiny_models,
                                                                             synthetic_benchmarks, wandb, monkeypatch):
    cell = tiny_cell("geo_pde/darcy")
    with monkeypatch.context() as stopped_during_upload:
        stopped_during_upload.setattr(FakeRun, "log_artifact", stop)
        with pytest.raises(Killed):
            train_cell(cell, 1, out=tmp_path, device="cpu", epochs=1, tracking=PROJECT)

    record = train_cell(cell, 1, out=tmp_path, device="cpu", epochs=1, resume=True, tracking=PROJECT)
    stopped, resumed = wandb.runs
    assert resumed.id == stopped.id
    assert resumed.summary["test/mean_error"] == record.test_mean and len(resumed.artifacts) == 1
    assert as_history(epochs_logged(resumed)) == list(record.history)
    assert not (checkpoint_folder(tmp_path, cell, 1) / RUN_ID_FILE).exists()


def test_the_train_command_logs_each_seed_to_the_project_and_entity_given(tmp_path, tiny_cell, tiny_models,
                                                                          synthetic_benchmarks, wandb, monkeypatch):
    cell = tiny_cell("nl6/dno")
    monkeypatch.setitem(CELLS, cell.id, cell)
    arguments = ["train", cell.id, "--seeds", "1", "2", "--epochs", "1", "--out", str(tmp_path), "--device", "cpu"]
    assert main([*arguments, "--wandb", "project", "--wandb-entity", "team"]) == 0
    assert [(run.fields["project"], run.fields["entity"], run.fields["config"]["seed"]) for run in wandb.runs] == [
        ("project", "team", 1), ("project", "team", 2)]
    with pytest.raises(SystemExit):
        main([*arguments, "--wandb-entity", "team"])


def test_without_the_flag_nothing_imports_wandb(tmp_path, tiny_cell, tiny_models, synthetic_benchmarks, no_wandb,
                                                monkeypatch):
    imported = subprocess.run([sys.executable, "-c", "import sys, paper.__main__; print('wandb' in sys.modules)"],
                              cwd=REPOSITORY, capture_output=True, text=True, check=True)
    assert imported.stdout.strip() == "False"
    cell = tiny_cell("nl6/dno")
    monkeypatch.setitem(CELLS, cell.id, cell)
    assert main(["train", cell.id, "--seeds", "1", "--epochs", "1", "--out", str(tmp_path), "--device", "cpu"]) == 0


def test_tracking_without_wandb_installed_names_its_group_and_no_command(tmp_path, tiny_cell, tiny_models,
                                                                          synthetic_benchmarks, no_wandb):
    """A sync command would carry its own groups, and on a GPU host the default ones replace CUDA's torch."""
    with pytest.raises(ImportError, match="`dev` dependency group") as missing:
        train_cell(tiny_cell("nl6/dno"), 1, out=tmp_path, device="cpu", epochs=1, tracking=PROJECT)
    assert not any(word in str(missing.value) for word in ("uv ", "sync --", "--group", "pip "))
