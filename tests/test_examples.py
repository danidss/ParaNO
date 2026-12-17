"""Every example runs as the READMEs show it, on the fixtures, and computes what it says it does."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

import nl6
from paper.benchmarks.the_well import store
from parano import Normalized, OperatorDataset, TrajectoryDataset, evaluate, load

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def run_example(name: str) -> dict:
    return runpy.run_path(str(EXAMPLES / name), run_name="__main__")


def printed_lines(capsys) -> list[str]:
    return capsys.readouterr().out.splitlines()


def test_every_example_is_run_here():
    tested = {name.removeprefix("test_").split("__")[0] for name in globals() if name.startswith("test_")}
    assert {path.stem for path in EXAMPLES.glob("*.py")} <= tested


def test_score_published_model__scores_the_published_weights_on_the_test_split_alone(hub, fake_hub, capsys):
    run_example("score_published_model.py")
    weights = hub / "danidss/ParaNO/nl6/sqg/s42"
    test = nl6.read_split(hub / "danidss/TheNL6/sqg/test.h5").arrays["trajectories"]
    reference = evaluate(load(weights), TrajectoryDataset(test, input_steps=10, output_steps=10))
    assert printed_lines(capsys) == [repr(reference)]
    assert fake_hub == ["danidss/ParaNO/nl6/sqg/s42/config.json", "danidss/ParaNO/nl6/sqg/s42/model.safetensors",
                        "danidss/TheNL6/sqg/test.h5"]


def test_use_thenl6__scores_persistence_by_the_rollout_protocol(hub, fake_hub, capsys):
    example = run_example("use_thenl6.py")
    valid, test = (nl6.read_split(hub / f"danidss/TheNL6/sqg/{split}.h5") for split in ("valid", "test"))
    frames = test.arrays["trajectories"].double()
    persisted = frames[:, 9:10].expand_as(frames[:, 10:])
    errors = [torch.linalg.vector_norm(p - t) / torch.linalg.vector_norm(t) for p, t in zip(persisted, frames[:, 10:])]
    shapes, indices, score = printed_lines(capsys)
    assert shapes == str({"trajectories": tuple(valid.arrays["trajectories"].shape)})
    assert indices == str(test.indices[:3])
    assert float(score) == pytest.approx(float(torch.stack(errors).mean()), rel=1e-12)
    assert torch.equal(example["inputs"], valid.arrays["trajectories"][:, :10].flatten(1, 2))
    assert torch.equal(example["targets"], valid.arrays["trajectories"][:, 10:])
    assert fake_hub == ["danidss/TheNL6/sqg/valid.h5", "danidss/TheNL6/sqg/test.h5"]


def test_thenl6_with_h5py__reads_a_split_as_nl6_does(dataset_folder):
    folder = dataset_folder("danidss/TheNL6")
    example = run_example("thenl6_with_h5py.py")
    stored = nl6.read_split(folder / "sqg" / "test.h5")
    np.testing.assert_array_equal(example["index"], stored.indices)
    trajectories = stored.arrays["trajectories"].numpy()
    np.testing.assert_array_equal(example["inputs"], trajectories[:, :10])
    np.testing.assert_array_equal(example["targets"], trajectories[:, 10:])


def test_the_well_with_h5py__reads_a_split_as_paper_does(dataset_folder):
    folder = dataset_folder("danidss/TheWell-ParaNO")
    example = run_example("the_well_with_h5py.py")
    windows = store.read(folder / "rayleigh_benard" / "test.h5")["trajectories"]
    np.testing.assert_array_equal(example["inputs"], windows[:, : store.INPUT_STEPS])
    np.testing.assert_array_equal(example["targets"], windows[:, store.INPUT_STEPS :])


def test_train_on_own_arrays__keeps_the_best_valid_epoch_and_saves_it(own_arrays, tiny_examples, capsys):
    example = run_example("train_on_own_arrays.py")
    model, record = example["model"], example["record"]
    assert isinstance(model, Normalized) and model.model.config.width == tiny_examples.width
    best = min(record.history, key=lambda epoch: epoch.valid_error)
    assert len(record.history) == tiny_examples.epochs and record.kept_epochs == {"best_valid": best.epoch}
    test = example["test"]
    assert printed_lines(capsys) == [f"epoch {best.epoch} kept, test error {evaluate(model, test):.4e}"]
    assert torch.equal(load(own_arrays / "my-parano")(test.inputs), model.cpu()(test.inputs))


def test_own_training_loop__runs_the_recipes_whole_schedule_and_scores_the_test_split(own_arrays, tiny_examples,
                                                                                      capsys):
    example = run_example("own_training_loop.py")
    model, loader = example["model"], example["loader"]
    assert model.config.width == tiny_examples.width
    assert example["scheduler"].last_epoch == example["scheduler"].total_steps == tiny_examples.epochs * len(loader)
    test = OperatorDataset(*(np.load(own_arrays / "test.npz")[key] for key in ("inputs", "targets")))
    assert printed_lines(capsys) == [repr(evaluate(model, test))]
