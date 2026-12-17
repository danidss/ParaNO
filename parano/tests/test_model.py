import dataclasses
import math
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from parano import ParaNO, ParaNOConfig, count_parameters, fraction_of_modes
from parano.layers import TimeEmbedding


def config(**overrides):
    settings = dict(in_channels=3, out_channels=2, grid=(16, 16), width=6, depth=2, rank=2, linear_rank=2,
                    modes=(8, 5), linear_modes=(4, 3))
    return ParaNOConfig(**{**settings, **overrides})


def expected_parameters(c: ParaNOConfig) -> int:
    width, blocks = c.width, c.num_bands + 2 * (c.num_bands - 2)
    paraproduct = 2 * c.rank * (width**2 + blocks * sum(c.modes))
    linear = 2 * c.linear_rank * (width**2 + sum(c.linear_modes)) + width**2 + width
    factor_split = 4 * width**2
    time = 2 * (width**2 + width) if c.time_steps else 0
    layer = width + linear + factor_split + paraproduct + 2
    lift_inputs = c.in_channels + (len(c.grid) if c.grid_coordinates else 0)
    return c.depth * layer + (lift_inputs + 1) * width + (width + 1) * c.out_channels + time


def nyquist_cap(grid):
    return (*grid[:-1], grid[-1] // 2 + 1)


def lattice(shape, dtype=torch.float32):
    """The lattice the published Geo-PDE runs appended to the data before the model. Only ``dtype`` is new, so float64
    compares too."""
    return torch.stack(torch.meshgrid(*(torch.linspace(0.0, 1.0, n, dtype=dtype) for n in shape), indexing="ij"))


def with_coordinates(x):
    grid = lattice(tuple(x.shape[2:]), x.dtype)
    return torch.cat([x, grid.expand(len(x), *grid.shape)], dim=1)


def model_and_twin_fed_the_lattice(dtype, **overrides):
    """The twin has no coordinates of its own and takes them as d more data channels, with the same weights."""
    model = ParaNO(config(grid_coordinates=True, **overrides)).to(dtype)
    c = model.config
    twin = ParaNO(dataclasses.replace(c, in_channels=c.in_channels + len(c.grid), grid_coordinates=False)).to(dtype)
    twin.load_state_dict(model.state_dict())
    return model, twin


def output_and_gradients(model, model_input, x):
    y = model(model_input)
    cotangent = torch.randn(y.shape, generator=torch.Generator().manual_seed(1), dtype=y.dtype)
    return y, torch.autograd.grad(y, [x, *model.parameters()], cotangent)


@pytest.mark.parametrize("overrides", [{}, {"time_steps": 4}, {"grid": (12, 10, 8), "modes": None, "linear_modes": None},
                                       {"grid_coordinates": True}])
def test_parameter_count_has_the_closed_form(overrides):
    c = config(**overrides)
    assert count_parameters(ParaNO(c)) == expected_parameters(c)


def test_complex_parameters_count_twice():
    module = nn.Module()
    module.real, module.complex = nn.Parameter(torch.zeros(3, 4)), nn.Parameter(torch.zeros(5, dtype=torch.complex64))
    assert count_parameters(module) == 3 * 4 + 2 * 5


@pytest.mark.parametrize("budget, settings", [
    (40_000, dict(in_channels=3, out_channels=2, grid=(16, 16))),
    (25_000, dict(in_channels=1, out_channels=4, grid=(16, 12), depth=2, time_steps=3, modes=(8, 4))),
    (9_000, dict(in_channels=2, out_channels=1, grid=(16,), depth=1, rank=2, linear_rank=2)),
])
def test_for_budget_takes_the_widest_width_within_the_budget(budget, settings):
    width = ParaNOConfig.for_budget(budget, **settings).width
    with torch.device("meta"):
        assert count_parameters(ParaNO(ParaNOConfig(**settings, width=width))) <= budget
        assert count_parameters(ParaNO(ParaNOConfig(**settings, width=width + 1))) > budget


def test_for_budget_draws_no_random_number():
    torch.manual_seed(0)
    state = torch.get_rng_state()
    ParaNOConfig.for_budget(40_000, in_channels=3, out_channels=2, grid=(16, 16))
    assert torch.equal(torch.get_rng_state(), state)


def test_for_budget_refuses_a_budget_no_width_meets():
    with pytest.raises(ValueError):
        ParaNOConfig.for_budget(10, in_channels=3, out_channels=2, grid=(16, 16))


@pytest.mark.parametrize("denominator", [8, 100])
def test_fraction_of_modes_rounds_the_exact_product_up_per_axis(denominator):
    for n in range(1, 1025):
        for k in range(1, denominator + 1):
            exact = Fraction(k, denominator)
            assert fraction_of_modes((n, 2 * n), k / denominator) == (math.ceil(exact * n), math.ceil(exact * (n + 1)))


@pytest.mark.parametrize("fraction", [0, -0.5, 1.5])
def test_fraction_of_modes_refuses_a_fraction_outside_the_unit_interval(fraction):
    with pytest.raises(ValueError):
        fraction_of_modes((16, 16), fraction)


@pytest.mark.parametrize("grid", [(64, 64), (85, 85), (101, 31), (12, 10, 8)])
def test_default_modes_are_every_mode_and_half_of_them_in_the_linear_branch(grid):
    c = ParaNOConfig(in_channels=1, out_channels=1, grid=grid, width=4)
    assert c.modes == nyquist_cap(grid)
    assert c.linear_modes == tuple(math.ceil(n / 2) for n in nyquist_cap(grid))


@pytest.mark.parametrize("grid, modes, linear_modes", [
    ((32,), (16,), (6,)), ((16, 12), (8, 5), (4, 3)), ((8, 8, 6), (4, 4, 3), (2, 2, 2)),
])
def test_forward_on_any_number_of_axes(grid, modes, linear_modes):
    model = ParaNO(config(grid=grid, modes=modes, linear_modes=linear_modes))
    assert model(torch.randn(2, 3, *grid)).shape == (2, 2, *grid)


@pytest.mark.parametrize("grid", [(32, 32), (8, 10)])
def test_runs_on_other_grids(grid):
    assert ParaNO(config()).eval()(torch.randn(1, 3, *grid)).shape == (1, 2, *grid)


def test_every_parameter_gets_a_gradient():
    model = ParaNO(config())
    model(torch.randn(2, 3, 16, 16)).square().mean().backward()
    assert all(p.grad is not None and bool(torch.any(p.grad != 0)) for p in model.parameters())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("overrides, grid", [
    ({}, None), ({}, (12, 10)), ({"time_steps": 3}, None), ({"grid": (16,), "modes": (6,), "linear_modes": (3,)}, None),
    ({"grid": (8, 8, 6), "modes": (4, 4, 3), "linear_modes": (2, 2, 2)}, None),
])
def test_grid_coordinates_equal_the_lattice_fed_as_channels(dtype, overrides, grid):
    model, twin = model_and_twin_fed_the_lattice(dtype, **overrides)
    x = torch.randn(2, 3, *(grid or model.config.grid), dtype=dtype, requires_grad=True)
    output, gradients = output_and_gradients(model, x, x)
    expected_output, expected_gradients = output_and_gradients(twin, with_coordinates(x), x)
    assert torch.equal(output, expected_output)
    assert all(torch.equal(got, expected) for got, expected in zip(gradients, expected_gradients, strict=True))


def test_grid_coordinates_calibrate_as_the_lattice_fed_as_channels():
    model, twin = model_and_twin_fed_the_lattice(torch.float64)
    x = torch.randn(4, 3, 16, 16, dtype=torch.float64)
    model.calibrate(x)
    twin.calibrate(with_coordinates(x))
    assert all(torch.equal(got, expected) for got, expected in zip(model.parameters(), twin.parameters(), strict=True))


def test_all_time_queries_are_concatenated():
    model = ParaNO(config(time_steps=3)).eval()
    x = torch.randn(2, 3, 16, 16)
    queries = [model(x, torch.full((2,), q)) for q in range(3)]
    torch.testing.assert_close(model(x), torch.cat(queries, dim=1))


def test_calibration_sets_the_paradifferential_branch_to_half_the_linear_one():
    model = ParaNO(config(depth=1))
    x = torch.randn(4, 3, 16, 16)
    model.calibrate(x)
    layer = model.layers[0]
    with torch.no_grad():
        linear, paradifferential = layer.branches(model.lift(x))
        ratio = (layer.paradifferential_gate * paradifferential).norm() / (layer.linear_gate * linear).norm()
    assert float(ratio) == pytest.approx(0.5, rel=1e-4)


def unclamped_calibration(layer, h):
    """Sec. A.2 before the clamp: c_P puts the paradifferential branch at half the linear one, and the gain brings
    the gated layer to unit gain."""
    linear, paradifferential = layer.branches(h)
    c_p = 0.5 * linear.norm() / paradifferential.norm()
    gain = h.norm() / (h + F.gelu(linear + c_p * paradifferential)).norm()
    return float(gain), float(c_p)


def clamped(gain):
    return min(max(gain, 1e-3), 1e3)


def test_calibration_clamps_the_gain_at_the_papers_lower_limit():
    """An input far below RMSNorm's eps leaves the branches to their biases, which swamp it."""
    torch.manual_seed(0)
    layer = ParaNO(config(depth=1)).double().layers[0]
    h = 1e-6 * torch.randn(2, 6, 16, 16, dtype=torch.float64)
    with torch.no_grad():
        gain, c_p = unclamped_calibration(layer, h)
        layer.calibrate(h)
    assert gain < 1e-3
    assert layer.linear_gate.item() == pytest.approx(clamped(gain), rel=1e-12)
    assert layer.paradifferential_gate.item() == pytest.approx(clamped(gain) * c_p, rel=1e-12)


def test_calibration_clamps_the_gain_at_the_papers_upper_limit():
    """Only the linear branch's bias is left, and h cancels it but for 1e-5 of itself. The paradifferential branch is
    then zero, so only the linear gate carries the gain."""
    layer = ParaNO(config(depth=1)).double().layers[0]
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.zero_()
        layer.linear_branch.local.bias.fill_(-0.75)
        h = -F.gelu(torch.full((2, 6, 16, 16), -0.75, dtype=torch.float64)) * (1 + 1e-5)
        linear, paradifferential = layer.branches(h)
        gain = float(h.norm() / (h + F.gelu(linear)).norm())
        layer.calibrate(h)
    assert not paradifferential.any()
    assert gain > 1e3
    assert layer.linear_gate.item() == clamped(gain)


def test_double_precision():
    model = ParaNO(config()).double()
    assert model(torch.randn(1, 3, 16, 16, dtype=torch.float64)).dtype == torch.float64


def time_embedding_before_it_followed_its_dtype(embedding, t):
    """The embedding as it was, with its features in float32 whatever its weights' dtype."""
    half = embedding.width // 2
    frequencies = torch.exp(-math.log(1e4) * torch.arange(half, device=t.device) / max(half, 1))
    angles = (t.float() / max(embedding.steps - 1, 1))[:, None] * frequencies[None, :]
    features = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
    if embedding.width % 2:
        features = torch.cat([features, torch.zeros_like(features[:, :1])], dim=-1)
    return embedding.mlp(features.to(embedding.mlp[0].weight.dtype))


@pytest.mark.parametrize("width, steps", [(6, 3), (7, 20)])
def test_a_float32_time_embedding_is_unchanged_by_following_its_weights_dtype(width, steps):
    torch.manual_seed(0)
    embedding, t = TimeEmbedding(width, steps), torch.arange(steps)
    with torch.no_grad():
        assert torch.equal(embedding(t), time_embedding_before_it_followed_its_dtype(embedding, t))


def test_invalid_settings_are_rejected():
    with pytest.raises(TypeError):
        ParaNOConfig(in_channels=3, out_channels=2, grid=(16, 16))
    with pytest.raises(ValueError):
        config(modes=(64, 5))
    with pytest.raises(ValueError):
        config(inverse_fft="raw")
    with pytest.raises(ValueError):
        config(grid=(16, 15), inverse_fft="packed")
    with pytest.raises(ValueError):
        ParaNOConfig.from_dict({**config().to_dict(), "remainder": True})
    with pytest.raises(ValueError):
        config(grid_coordinates=1)
    with pytest.raises(ValueError):
        ParaNO(config())(torch.randn(1, 4, 16, 16))
    with pytest.raises(ValueError):
        ParaNO(config(grid_coordinates=True))(with_coordinates(torch.randn(1, 3, 16, 16)))


def test_adamw_on_real_views_matches_complex_parameters():
    real = nn.Parameter(torch.randn(4, 3, 2))
    complex_ = nn.Parameter(torch.view_as_complex(real.detach().clone()))
    target = torch.randn(4, 3, dtype=torch.complex64)
    for parameter, as_complex in ((real, torch.view_as_complex), (complex_, lambda p: p)):
        optimizer = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.01)
        for _ in range(3):
            optimizer.zero_grad()
            (as_complex(parameter) - target).abs().pow(2).sum().backward()
            optimizer.step()
    torch.testing.assert_close(torch.view_as_complex(real.detach()), complex_.detach())
