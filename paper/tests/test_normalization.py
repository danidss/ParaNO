from __future__ import annotations

import pytest
import torch
from torch import nn

from parano import Normalized, TimeQueryDataset
from paper.normalization import Normalizers, field_normalizer, normalized


def field_statistics_before(x):
    """``Normalizer.fit(x, mode="field")`` as parano computed it, kept as the reference."""
    x = torch.as_tensor(x, dtype=torch.float64)
    dims = [0, *range(2, x.ndim)]
    channel_mean = x.mean(dim=dims)
    channel_std = (x.pow(2).mean(dim=dims) - channel_mean**2).clamp_min(0).sqrt()
    field = x.mean(dim=0)
    pixels = tuple(range(1, field.ndim))
    signal = (x.pow(2).mean(dim=0) - field**2).clamp_min(0).mean(dim=pixels).sqrt()
    constant = signal <= 1e-6 * channel_std
    shape = (-1, *([1] * len(pixels)))
    return torch.where(constant.view(shape), channel_mean.view(shape), field), torch.where(constant, channel_std, signal)


def inputs_with_coordinates():
    """A varying field and the two coordinate channels the Geo-PDE inputs carried, which no sample changes."""
    coordinates = torch.stack(torch.meshgrid(torch.linspace(0, 1, 6), torch.linspace(0, 1, 5), indexing="ij"))
    return torch.cat([torch.randn(7, 1, 6, 5) * 3 + 1, coordinates.expand(7, 2, 6, 5)], dim=1)


def test_the_field_normalizer_is_the_one_before():
    x = inputs_with_coordinates()
    normalizer = field_normalizer(x)
    mean, std = field_statistics_before(x)
    assert torch.equal(normalizer.mean, mean.float()) and torch.equal(normalizer.std, std.float().clamp_min(1e-7))


def test_the_field_normalizer_removes_a_shared_structure_and_keeps_constant_channels():
    base = torch.linspace(0, 1, 16).view(1, 1, 4, 4)
    x = torch.cat([base + 1e-3 * torch.randn(8, 1, 4, 4), base.expand(8, 1, 4, 4)], dim=1)
    normalizer = field_normalizer(x)
    assert normalizer.mean.shape == (2, 4, 4)
    assert float(normalizer.encode(x)[:, 0].pow(2).mean()) == pytest.approx(1.0, rel=1e-3)
    torch.testing.assert_close(normalizer.mean[1], torch.full((4, 4), float(base.mean())))


def time_query_training_data():
    return TimeQueryDataset(torch.randn(6, 1, 4, 4), torch.randn(6, 3 * 2, 4, 4), steps=3)


def test_channel_normalizers_are_parano_ones_fitted_on_the_training_data():
    train, model = time_query_training_data(), nn.Identity()
    expected = Normalized.from_training_data(model, train).state_dict()
    found = normalized(model, Normalizers(input="channel", output="channel"), train).state_dict()
    assert found.keys() == expected.keys() and all(torch.equal(found[key], expected[key]) for key in expected)


def test_a_field_input_normalizer_holds_the_field_statistics_and_no_normalizer_leaves_the_model_bare():
    train, model = time_query_training_data(), nn.Identity()
    wrapped = normalized(model, Normalizers(input="field", output=None), train)
    assert torch.equal(wrapped.input.mean, field_normalizer(train.inputs).mean) and wrapped.output is None
    assert normalized(model, Normalizers(input=None, output=None), train) is model


def test_an_unknown_kind_of_normalizer_is_refused():
    with pytest.raises(ValueError, match="channel"):
        Normalizers(input="pointwise", output=None)
