from __future__ import annotations

import random
import re

import numpy as np
import pytest
import torch

from parano import (Normalized, Normalizer, OperatorDataset, ParaNO, ParaNOConfig, TimeQueryDataset, TrajectoryDataset,
                    evaluate, predict, relative_errors, relative_l2)


def tiny(in_channels, out_channels, **overrides):
    return ParaNO(ParaNOConfig(in_channels=in_channels, out_channels=out_channels, grid=(8, 8), width=4, depth=1,
                               rank=1, linear_rank=1, modes=(4, 3), linear_modes=(2, 2), **overrides))


def model_and_dataset(kind: str):
    if kind == "operator":
        return tiny(2, 1), OperatorDataset(torch.randn(5, 2, 8, 8), torch.randn(5, 1, 8, 8))
    if kind == "rollout":
        return tiny(2, 1), TrajectoryDataset(torch.randn(5, 4, 1, 8, 8), input_steps=2, output_steps=2)
    return tiny(2, 2, time_steps=3), TimeQueryDataset(torch.randn(5, 2, 8, 8), torch.randn(5, 6, 8, 8), steps=3)


def test_relative_l2_is_one_ratio_per_sample():
    prediction, target = torch.randn(3, 2, 5), torch.randn(3, 2, 5)
    expected = torch.stack([(p - t).norm() / t.norm() for p, t in zip(prediction, target)])
    torch.testing.assert_close(relative_l2(prediction, target), expected)


@pytest.mark.parametrize("kind", ["operator", "rollout", "time_queries"])
def test_relative_errors_are_float64_ratios_of_each_sample_in_dataset_order(kind):
    model, dataset = model_and_dataset(kind)
    predictions = predict(model, dataset, batch_size=2)
    expected = torch.stack([(predictions[i].double() - dataset[i][1].double()).norm() / dataset[i][1].double().norm()
                            for i in range(len(dataset))])
    errors = relative_errors(model, dataset, batch_size=2)
    assert errors.dtype == torch.float64
    torch.testing.assert_close(errors, expected, rtol=1e-12, atol=0)
    assert evaluate(model, dataset, batch_size=2) == float(errors.mean())


@pytest.mark.parametrize("kind", ["operator", "rollout", "time_queries"])
def test_evaluation_leaves_every_random_state_unchanged(kind):
    model, dataset = model_and_dataset(kind)
    states = random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state()
    evaluate(model, dataset, batch_size=2)
    predict(model, dataset, batch_size=2)
    assert random.getstate() == states[0]
    assert np.array_equal(np.random.get_state()[1], states[1])
    assert torch.equal(torch.get_rng_state(), states[2])


def test_evaluation_warns_when_it_is_not_in_ieee_fp32(monkeypatch):
    _, dataset = model_and_dataset("operator")
    model = torch.nn.Conv2d(2, 1, 1)
    with torch.autocast("cpu"), pytest.warns(UserWarning, match="autocast is on"):
        evaluate(model, dataset)
    if torch.__version__ >= (2, 9):
        monkeypatch.setattr(torch.backends.mkldnn.matmul, "fp32_precision", "bf16")
        reduced = "bf16"
    else:  # one setting for every backend
        monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "medium")
        reduced = "medium"
    with pytest.warns(UserWarning, match=f"fp32 matmul precision is '{reduced}'"):
        evaluate(model, dataset)


def test_a_normalized_time_query_model_answers_every_query_as_its_calls_do():
    model, dataset = model_and_dataset("time_queries")
    normalized = Normalized.from_training_data(model, dataset).eval()
    x = dataset.inputs[:2]
    calls = [normalized(x, torch.full((len(x),), step)) for step in range(dataset.protocol.steps)]
    assert torch.equal(normalized(x), torch.cat(calls, dim=1))


@pytest.mark.parametrize("statistic_shape", [(3,), (3, 4, 4)])
def test_decode_inverts_encode(statistic_shape):
    x = torch.randn(10, 3, 4, 4)
    normalizer = Normalizer(torch.randn(statistic_shape), torch.rand(statistic_shape) + 0.5)
    torch.testing.assert_close(normalizer.decode(normalizer.encode(x)), x)


def test_channel_normalizer_standardizes_each_channel():
    x = torch.randn(10, 3, 4, 4) * torch.tensor([1.0, 5.0, 0.1]).view(1, 3, 1, 1) + 2
    z = Normalizer.from_data(x).encode(x)
    torch.testing.assert_close(z.mean(dim=(0, 2, 3)), torch.zeros(3), atol=1e-5, rtol=0)
    torch.testing.assert_close(z.pow(2).mean(dim=(0, 2, 3)), torch.ones(3), atol=1e-4, rtol=0)


def test_a_per_point_normalizer_refuses_another_grid_and_names_its_own():
    normalizer = Normalizer(torch.zeros(2, 4, 4), torch.ones(2))
    with pytest.raises(ValueError, match=r"\(4, 4\) grid"):
        normalizer.encode(torch.randn(1, 2, 8, 8))


@pytest.mark.parametrize("dataset, message", [
    (lambda: OperatorDataset(np.zeros((4, 8)), np.zeros((4, 8))), "Expected (N, C, *grid)"),
    (lambda: OperatorDataset(np.zeros((4, 1, 8)), np.zeros((4, 8))), "Expected (N, C, *grid)"),
    (lambda: OperatorDataset(np.zeros((4, 1, 8)), np.zeros((5, 1, 8))), "different sample counts"),
    (lambda: TrajectoryDataset(np.zeros((4, 4, 8)), input_steps=2, output_steps=2), "Expected (N, T, C, *grid)"),
])
def test_arrays_of_another_layout_are_refused_with_what_is_wrong(dataset, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        dataset()


def test_trajectories_must_hold_exactly_one_window():
    with pytest.raises(ValueError, match="cut them into windows"):
        TrajectoryDataset(torch.randn(2, 5, 1, 4, 4), input_steps=2, output_steps=2)
    with pytest.raises(ValueError, match="too short"):
        TrajectoryDataset(torch.randn(2, 3, 1, 4, 4), input_steps=2, output_steps=2)
