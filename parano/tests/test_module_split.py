"""The model split by paper object against the model before the split, kept in ``model_before_split.py`` as the
reference. With the same weights, carried over by ``state_dict_after_split``, outputs agree to the bit in float32, and
outputs and every gradient in float64. A seed also draws the same initial weights, so a run from a seed starts where it
did."""

from __future__ import annotations

import re

import pytest
import torch
from torch import Tensor

from parano import ParaNO, ParaNOConfig

import model_before_split as before

MODEL_KEY_RENAMES = {"lift.": "lift.", "time.": "time_embedding.", "project.": "project."}
LAYER_KEY_RENAMES = {
    "linear_scale": "linear_gate",
    "nonlinear_scale": "paradifferential_gate",
    "norm.": "norm.",
    "spectral.core": "linear_branch.spectral.channel_mixing",
    "spectral.factors.": "linear_branch.spectral.frequency_profiles.",
    "pointwise.": "linear_branch.local.",
    "usplit.": "paradifferential_branch.factor_split.",
    "paraproduct.bank.core": "paradifferential_branch.kernel.channel_mixing",
    "paraproduct.bank.factors.": "paradifferential_branch.kernel.frequency_profiles.",
}
UNSTACKED_KEY = "paradifferential_branch.kernel.channel_mixing"  # its leading axis of one kept the parano/1 layout


def key_after_split(key: str) -> str:
    layer = re.fullmatch(r"(layers\.\d+\.)(.+)", key)
    prefix, rest, renames = (layer[1], layer[2], LAYER_KEY_RENAMES) if layer else ("", key, MODEL_KEY_RENAMES)
    [(old, new)] = [(old, new) for old, new in renames.items() if rest.startswith(old)]
    return prefix + new + rest[len(old):]


def state_dict_after_split(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Also maps gradients keyed by parameter name."""
    mapped = {key_after_split(key): value for key, value in state.items()}
    return {key: value[0] if key.endswith(UNSTACKED_KEY) else value for key, value in mapped.items()}


SETTINGS = {
    "operator": dict(in_channels=3, out_channels=2, grid=(16, 16), modes=(8, 5), linear_modes=(4, 3)),
    "every_mode": dict(in_channels=2, out_channels=1, grid=(16, 16)),
    "time_queries": dict(in_channels=2, out_channels=3, grid=(16, 12), modes=(8, 5), linear_modes=(4, 3), time_steps=3),
    "packed": dict(in_channels=2, out_channels=1, grid=(16, 16), modes=(10, 9), linear_modes=(4, 3),
                   inverse_fft="packed"),
    "one_axis": dict(in_channels=2, out_channels=1, grid=(16,), modes=(6,), linear_modes=(3,)),
    "three_axes": dict(in_channels=2, out_channels=1, grid=(6, 7, 8), modes=(5, 4, 3), linear_modes=(3, 3, 2)),
}


def config(name: str) -> ParaNOConfig:
    return ParaNOConfig(**SETTINGS[name], width=6, depth=2, rank=2, linear_rank=2)


def reference_and_split(name: str) -> tuple[before.ParaNO, ParaNO]:
    """Every reference weight is moved off its initial value, so weights that start alike (the gates, the norms) differ
    and a key carried to the wrong place shows. The split model is built from another seed, so only the carried-over
    weights can make it agree."""
    torch.manual_seed(0)
    reference = before.ParaNO(config(name))
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    torch.manual_seed(1)
    split = ParaNO(config(name))
    split.load_state_dict(state_dict_after_split(reference.state_dict()))
    return reference, split


def model_inputs(c: ParaNOConfig, grid=None, *, batch: int = 2, dtype=torch.float32) -> tuple[Tensor, Tensor | None]:
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(batch, c.in_channels, *(grid or c.grid), generator=generator, dtype=dtype)
    return x, torch.arange(batch) % c.time_steps if c.time_steps else None


def run(model, x: Tensor, t: Tensor | None) -> Tensor:
    return model(x) if t is None else model(x, t)


def output_and_gradients(model, x: Tensor, t: Tensor | None) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    x = x.clone().requires_grad_()
    y = run(model, x, t)
    cotangent = torch.randn(y.shape, generator=torch.Generator().manual_seed(3), dtype=y.dtype)
    names, parameters = zip(*model.named_parameters())
    input_gradient, *parameter_gradients = torch.autograd.grad(y, [x, *parameters], cotangent)
    return y.detach(), input_gradient, dict(zip(names, parameter_gradients))


def assert_equal_by_key(got: dict[str, Tensor], expected: dict[str, Tensor]) -> None:
    assert got.keys() == expected.keys()
    assert all(torch.equal(got[key], expected[key]) for key in got)


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_a_seed_draws_the_same_initial_weights(name):
    torch.manual_seed(4)
    reference = before.ParaNO(config(name))
    torch.manual_seed(4)
    split = ParaNO(config(name))
    assert_equal_by_key(split.state_dict(), state_dict_after_split(reference.state_dict()))


@pytest.mark.parametrize("name, evaluated", [(name, None) for name in sorted(SETTINGS)] + [("operator", (12, 10))])
def test_the_same_weights_compute_the_same_function_in_float32(name, evaluated):
    reference, split = reference_and_split(name)
    x, t = model_inputs(split.config, evaluated)
    assert torch.equal(run(split, x, t), run(reference, x, t))


@pytest.mark.parametrize("name, evaluated", [(name, None) for name in sorted(SETTINGS)] + [("operator", (12, 10))])
def test_the_same_weights_give_the_same_outputs_and_gradients_in_float64(name, evaluated):
    reference, split = (model.double() for model in reference_and_split(name))
    x, t = model_inputs(split.config, evaluated, dtype=torch.float64)
    output, input_gradient, parameter_gradients = output_and_gradients(split, x, t)
    expected_output, expected_input_gradient, expected_parameter_gradients = output_and_gradients(reference, x, t)
    assert torch.equal(output, expected_output)
    assert torch.equal(input_gradient, expected_input_gradient)
    assert_equal_by_key(parameter_gradients, state_dict_after_split(expected_parameter_gradients))


@pytest.mark.parametrize("name", ["operator", "packed", "three_axes"])
def test_calibration_sets_the_same_gates(name):
    reference, split = (model.double() for model in reference_and_split(name))
    x, _ = model_inputs(split.config, batch=4, dtype=torch.float64)
    reference.calibrate(x)
    split.calibrate(x)
    assert_equal_by_key(split.state_dict(), state_dict_after_split(reference.state_dict()))
