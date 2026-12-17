import json
import re
import shutil

import h5py
import numpy as np
import pytest
import torch

import nl6
from nl6 import TASKS, build, read_report, read_split
from nl6.build import write_reports
from nl6.checks import Samples, run_checks
from nl6.data import FILES, PARTS, REVISION
from nl6.files import FORMAT, write_report, write_split
from nl6.generators import SEED
from nl6.hub import sha256
from nl6.splits import SPLITS, split_indices


def test_train_and_valid_are_pytorchs_seed_42_random_split_of_the_first_1200_samples():
    train, valid = torch.utils.data.random_split(range(1200), [1000, 200], generator=torch.Generator().manual_seed(42))
    indices = split_indices(TASKS["sqg"])
    assert (indices["train"], indices["valid"]) == (list(train.indices), list(valid.indices))


@pytest.mark.parametrize("name", sorted(TASKS))
def test_splits_take_their_sizes_from_the_task_and_hold_every_sample_once(name):
    task, indices = TASKS[name], split_indices(TASKS[name])
    total = task.n_train + task.n_valid + task.n_test
    assert {split: len(indices[split]) for split in SPLITS} == {"train": task.n_train, "valid": task.n_valid,
                                                                "test": task.n_test}
    assert sorted(indices["train"] + indices["valid"] + indices["test"]) == list(range(total))
    assert indices["test"] == list(range(task.n_train + task.n_valid, total))


def test_the_pinned_files_are_every_tasks_splits_and_reports():
    assert set(FILES) == {f"{name}/{part}.h5" for name in TASKS for part in PARTS}


def test_every_published_file_is_pinned_by_a_sha256_and_a_size():
    assert all(re.fullmatch("[0-9a-f]{64}", digest) and size > 0 for digest, size in FILES.values())


def test_the_hugging_face_revision_is_a_commit():
    assert re.fullmatch("[0-9a-f]{40}", REVISION)


def test_a_split_file_keeps_its_samples_numbers_and_parameters(tmp_path, shrink):
    task = shrink("vaw")
    arrays = nl6.generate(task, [5, 0, 3])
    path = write_split(tmp_path / "valid.h5", task, "valid", [5, 0, 3], arrays)
    stored = read_split(path)
    assert (stored.task, stored.split, stored.indices) == (task, "valid", [5, 0, 3])
    assert torch.equal(stored.attempts, torch.from_numpy(arrays["attempts"]))
    assert set(stored.arrays) == {"trajectories", "static"}
    for key, value in stored.arrays.items():
        assert value.dtype == torch.float32 and torch.equal(value, torch.from_numpy(arrays[key]))


def test_a_file_of_another_format_is_refused(tmp_path):
    with h5py.File(tmp_path / "train.h5", "w") as handle:
        handle.attrs["format"] = "nl6/1"
    with pytest.raises(ValueError, match=FORMAT):
        read_split(tmp_path / "train.h5")


def test_build_writes_each_split_with_the_recipes_samples_at_their_numbers(tmp_path, shrink):
    task = shrink("hyp")
    total = task.n_train + task.n_valid + task.n_test
    recipe = task.generate(total, seed=SEED, params=task.params)
    folder = build("hyp", tmp_path)
    for split, indices in split_indices(task).items():
        stored = read_split(folder / f"{split}.h5")
        assert stored.indices == indices
        for key, value in stored.arrays.items():
            np.testing.assert_array_equal(value.numpy(), recipe[key][indices])


def test_a_report_reads_back_as_written(tmp_path, shrink):
    task = shrink("hyp")
    arrays = {key: torch.from_numpy(value) for key, value in nl6.generate(task, range(6)).items()}
    report = run_checks(Samples(task, task.params, SEED, arrays, [0, 1, 2, 3], [4, 5])).full()
    stored = read_report(write_report(tmp_path / "test.h5", task, report))
    assert (stored["task"], stored["passed"], stored["diagnostics"]) == ("hyp", report["passed"],
                                                                          json.loads(json.dumps(report["diagnostics"])))
    for key, check in report["checks"].items():
        np.testing.assert_equal(stored["checks"][key]["value"], check["value"])
        if "values" in check:
            np.testing.assert_array_equal(stored["checks"][key]["values"], check["values"])
    for key, null in report["nulls"].items():
        np.testing.assert_array_equal(stored["nulls"][key]["errors"], null["errors"])


def test_the_reports_cover_train_and_valid_then_test_with_baselines_scored_on_valid_then_test(tmp_path, shrink):
    task = shrink("hyp")
    folder = build("hyp", tmp_path)
    summaries = write_reports(folder)
    published, test = read_report(folder / "checks" / "train_valid.h5"), read_report(folder / "checks" / "test.h5")
    assert {name: summary["samples"] for name, summary in summaries.items()} == {
        "train_valid": task.n_train + task.n_valid, "test": task.n_test}
    assert published["checks"]["C6a"]["values"].shape == (task.n_train + task.n_valid,)
    assert test["checks"]["C6a"]["values"].shape == (task.n_test,)
    assert len(published["nulls"]["trivial"]["errors"]) == task.n_valid
    assert len(test["nulls"]["trivial"]["errors"]) == task.n_test


@pytest.fixture
def hub(tmp_path, monkeypatch, shrink):
    """A fake Hugging Face holding a built tiny task, pinned, which records every file downloaded from it."""
    shrink("hyp")
    published = build("hyp", tmp_path / "published")
    downloads = []

    def download(repository, file, *, repo_type, revision, local_dir):
        downloads.append(file)
        (local_dir / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(published.parent / file, local_dir / file)

    for split in SPLITS:
        path = published / f"{split}.h5"
        monkeypatch.setitem(FILES, f"hyp/{split}.h5", (sha256(path), path.stat().st_size))
    monkeypatch.setattr("nl6.hub.hf_hub_download", download)
    monkeypatch.setattr("nl6.hub.REVISION", "0" * 40)
    monkeypatch.setenv("NL6_DATA", str(tmp_path / "cache"))
    return published, downloads


def test_a_benchmark_downloads_only_the_split_it_reads(hub):
    published, downloads = hub
    bench = nl6.load("hyp")
    assert bench.score(lambda x: torch.zeros(len(x), 2, 8, 8)) == pytest.approx(1.0)
    assert downloads == ["hyp/test.h5"]
    assert bench.indices("valid") == read_split(published / "valid.h5").indices
    assert downloads == ["hyp/test.h5", "hyp/valid.h5"]


def test_a_cached_file_whose_bytes_changed_is_refused(hub, tmp_path):
    nl6.fetch("hyp", "train")
    with h5py.File(tmp_path / "cache" / "hyp" / "train.h5", "a") as handle:
        handle["inputs"][0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="not TheNL6's file"):
        nl6.load("hyp").arrays("train")


def test_only_published_parts_can_be_fetched():
    with pytest.raises(ValueError, match="no hyp/extra.h5"):
        nl6.fetch("hyp", "extra")
