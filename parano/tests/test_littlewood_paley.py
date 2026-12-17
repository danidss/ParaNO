"""References: the constant one, the low-pass filters applied directly, and the band sums written out."""

import pytest
import torch

from parano.fourier import rfft_shape, wavenumbers
from parano.littlewood_paley import adjacent_band_sums, band_count, band_masks, low_pass, low_pass_sums

GRIDS = [(8,), (15,), (16, 16), (15, 12), (6, 7, 8)]


def band_filtered(grid):
    """A random field split into its bands, stacked along dim 2."""
    field = torch.randn(1, 2, *grid, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    dims = tuple(range(2, field.ndim))
    masks = band_masks(grid, band_count(grid), dtype=torch.float64)
    spectra = torch.fft.rfftn(field, dim=dims).unsqueeze(2) * masks
    blocks = torch.fft.irfftn(spectra, s=grid, dim=tuple(d + 1 for d in dims))
    return field, blocks


@pytest.mark.parametrize("grid", GRIDS)
def test_bands_are_a_partition_of_unity(grid):
    masks = band_masks(grid, band_count(grid), dtype=torch.float64)
    torch.testing.assert_close(masks.sum(0), torch.ones(rfft_shape(grid), dtype=torch.float64))
    assert masks.min() > -1e-12


@pytest.mark.parametrize("grid", GRIDS)
def test_the_band_count_is_the_index_of_the_first_low_pass_covering_the_grid(grid):
    bands = band_count(grid)
    radius = wavenumbers(grid)
    assert torch.all(low_pass(radius, bands) == 1)
    assert not torch.all(low_pass(radius, bands - 1) == 1)


@pytest.mark.parametrize("grid", GRIDS)
def test_low_pass_sums_are_the_low_pass_filters(grid):
    field, blocks = band_filtered(grid)
    dims = tuple(range(2, field.ndim))
    radius = wavenumbers(grid)
    sums = low_pass_sums(blocks)
    assert sums.shape[2] == band_count(grid) - 2
    for position in range(sums.shape[2]):  # paired with band position + 2
        expected = torch.fft.irfftn(torch.fft.rfftn(field, dim=dims) * low_pass(radius, position), s=grid, dim=dims)
        torch.testing.assert_close(sums[:, :, position], expected)


@pytest.mark.parametrize("grid", GRIDS)
def test_adjacent_band_sums_add_each_band_to_its_neighbours(grid):
    _, blocks = band_filtered(grid)
    count = blocks.shape[2]
    sums = adjacent_band_sums(blocks)
    for band in range(count):
        neighbours = range(max(band - 1, 0), min(band + 2, count))
        torch.testing.assert_close(sums[:, :, band], sum(blocks[:, :, n] for n in neighbours))
