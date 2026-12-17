"""References: RMSNorm and the transformer's sinusoidal time embedding, written out from their formulas."""

import itertools
import math

import pytest
import torch

from parano.layers import RMSNorm, TimeEmbedding


def rms_norm_per_point(v, weight):
    """``v / sqrt(mean(v²) + eps) · w`` over the channels of each point, with RMSNorm's usual eps of 1e-6."""
    normalized = torch.empty_like(v)
    for sample, *point in itertools.product(range(len(v)), *map(range, v.shape[2:])):
        channels = v[(sample, slice(None), *point)]
        normalized[(sample, slice(None), *point)] = channels / math.sqrt(channels.square().mean() + 1e-6) * weight
    return normalized


def sinusoid(t, width, steps):
    """cos then sin of ``t / (T - 1) · 10000^(-i / half)``, with a zero after them for an odd width."""
    half = width // 2
    features = torch.zeros(len(t), width, dtype=torch.float64)
    for row, time in enumerate(t.tolist()):
        for i in range(half):
            angle = time / (steps - 1) * 10000 ** (-i / half)
            features[row, i], features[row, half + i] = math.cos(angle), math.sin(angle)
    return features


@pytest.mark.parametrize("grid", [(7,), (5, 4)])
def test_rms_norm_divides_each_point_by_its_root_mean_square_over_the_channels(grid):
    generator = torch.Generator().manual_seed(0)
    norm = RMSNorm(6).double()
    with torch.no_grad():
        norm.weight.copy_(torch.randn(6, generator=generator, dtype=torch.float64))
    v = torch.randn(2, 6, *grid, generator=generator, dtype=torch.float64)
    torch.testing.assert_close(norm(v), rms_norm_per_point(v, norm.weight.detach()), rtol=1e-12, atol=0)


@pytest.mark.parametrize("width", [6, 7])
def test_the_time_embedding_feeds_the_sinusoid_of_the_time_to_its_mlp(width):
    steps = 5
    torch.manual_seed(0)
    embedding = TimeEmbedding(width, steps).double()
    t = torch.arange(steps)
    with torch.no_grad():
        expected = embedding.mlp(sinusoid(t, width, steps))
        torch.testing.assert_close(embedding(t), expected, rtol=1e-12, atol=0)
