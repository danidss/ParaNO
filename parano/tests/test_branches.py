"""References: Eq. 2, Eq. 3 and Eq. 5 evaluated one wavenumber at a time, Eq. 1's band products written as loops,
``conv1d``, and the pointwise product."""

import itertools
import math

import pytest
import torch
import torch.nn.functional as F

from parano.fourier import ModeWindow, rfft_shape
from parano.inverse_fft import irfftn_hermitian
from parano.layers import Pointwise
from parano.linear_branch import FactorizedSpectralConv, LinearBranch
from parano.littlewood_paley import band_count, band_masks
from parano.paradifferential import (FreeModesKernel, ParadifferentialBranch, interaction_block_count,
                                     interaction_products)


def assert_within(got, expected, tolerance=1e-12):
    """Equal up to summation order: every difference within ``tolerance`` of the largest entry."""
    assert got.shape == expected.shape
    assert (got - expected).abs().max() <= tolerance * expected.abs().max()


def kept_wavenumbers(grid, modes):
    """Every wavenumber the grid has among those a profile stores: from 0 on the halved last axis, centred on 0 on the
    others."""
    last = len(grid) - 1
    for axis, (n, m) in enumerate(zip(grid, modes)):
        on_grid = range(n // 2 + 1) if axis == last else range(-(n // 2), (n + 1) // 2)
        stored = range(m) if axis == last else range(-(m // 2), m - m // 2)
        yield [k for k in stored if k in on_grid]


def kernel_at(channel_mixing, profiles, modes, k):
    """Eq. 3 at the wavenumber ``k``: ``Σ_r X_1[..., r, k_1] ... X_d[..., r, k_d] A[r]``."""
    last = len(k) - 1
    stored = [k_a if axis == last else k_a + m // 2 for axis, (k_a, m) in enumerate(zip(k, modes))]
    weights = math.prod(torch.view_as_complex(p)[..., s] for p, s in zip(profiles, stored))
    return torch.einsum("...r,rio->...io", weights, torch.view_as_complex(channel_mixing))


def every_kept_mode(grid, modes):
    """Each kept wavenumber with its index into an rfft spectrum, where a negative wavenumber counts from the end."""
    for k in itertools.product(*kept_wavenumbers(grid, modes)):
        yield k, (..., *k)


def linear_branch_per_mode(branch: LinearBranch, h):
    grid, conv = tuple(h.shape[2:]), branch.spectral
    h_hat = torch.fft.rfftn(h, dim=tuple(range(2, h.ndim)))
    out_hat = torch.zeros_like(h_hat)
    for k, index in every_kept_mode(grid, conv.modes):
        kernel = kernel_at(conv.channel_mixing, conv.frequency_profiles, conv.modes, k)
        out_hat[index] = torch.einsum("bi,io->bo", h_hat[index], kernel)
    local = torch.einsum("oi,bi...->bo...", branch.local.weight, h) + branch.local.bias.view(-1, *[1] * len(grid))
    return local + irfftn_hermitian(out_hat, grid)


@pytest.mark.parametrize("grid, modes, evaluated", [
    ((16,), (5,), (16,)),
    ((8, 6), (5, 3), (8, 6)),
    ((8, 6), (5, 3), (4, 4)),  # a coarser grid keeps only the wavenumbers it has
    ((7, 6), (4, 4), (7, 6)),
    ((6, 5, 4), (3, 4, 2), (6, 5, 4)),
])
def test_the_linear_branch_is_eq_5_at_every_mode(grid, modes, evaluated):
    torch.manual_seed(0)
    branch = LinearBranch(3, modes, rank=2, inverse_fft=irfftn_hermitian).double()
    h = torch.randn(2, 3, *evaluated, dtype=torch.float64)
    assert_within(branch(h), linear_branch_per_mode(branch, h))


@pytest.mark.parametrize("grid, modes", [((7,), (4,)), ((8, 6), (5, 3)), ((6, 5, 4), (3, 4, 2))])
def test_the_free_modes_kernel_is_eq_3_at_every_mode(grid, modes):
    torch.manual_seed(0)
    kernel = FreeModesKernel(blocks=4, channels=3, modes=modes, rank=2).double()
    blocks = torch.randn(2, 3, 4, *rfft_shape(grid), dtype=torch.complex128)
    window = ModeWindow.of(grid, modes)
    expected = blocks.new_zeros(2, 3, *rfft_shape(grid))
    for k, index in every_kept_mode(grid, modes):
        expected[index] = torch.einsum("bin,nio->bo", blocks[index], kernel_at(kernel.channel_mixing,
                                                                                kernel.frequency_profiles, modes, k))
    assert_within(window.scatter(kernel(window.gather(blocks), window)), expected)


@pytest.mark.parametrize("grid", [(16,), (12, 10), (6, 6, 6)])
def test_the_interaction_products_add_up_to_the_product(grid):
    generator = torch.Generator().manual_seed(0)
    u, v = torch.randn(2, 2, 3, *grid, generator=generator, dtype=torch.float64)
    dims = tuple(range(2, u.ndim))
    masks = band_masks(grid, band_count(grid), dtype=torch.float64)
    products = interaction_products(torch.fft.rfftn(u, dim=dims), torch.fft.rfftn(v, dim=dims), masks, grid,
                                    irfftn_hermitian)
    assert products.shape[2] == interaction_block_count(band_count(grid))
    torch.testing.assert_close(products.sum(dim=2), u * v)


def eq_1_blocks(u_hat, v_hat, grid, count):
    """Eq. 1's products of band pieces: R_m for every band, then LH_m and HL_m for m ≥ 2."""
    masks = band_masks(grid, count, dtype=torch.float64)
    du = [irfftn_hermitian(u_hat * masks[i], grid) for i in range(count)]
    dv = [irfftn_hermitian(v_hat * masks[i], grid) for i in range(count)]
    remainders = [du[m] * sum(dv[i] for i in range(count) if abs(i - m) <= 1) for m in range(count)]
    low_highs = [sum(du[i] for i in range(m - 1)) * dv[m] for m in range(2, count)]
    high_lows = [du[m] * sum(dv[i] for i in range(m - 1)) for m in range(2, count)]
    # R, LH, HL is the order in which stored weights hold the blocks' profiles, so a checkpoint pairs each with its own.
    return remainders + low_highs + high_lows


def paradifferential_branch_per_block(branch: ParadifferentialBranch, h):
    """Eq. 2 block by block: each of Eq. 1's blocks through its own profiles (Eq. 3), one kept mode at a time."""
    grid, kernel = tuple(h.shape[2:]), branch.kernel
    u_hat, v_hat = branch.factor_split(h)
    out_hat = torch.zeros_like(u_hat)
    for n, block in enumerate(eq_1_blocks(u_hat, v_hat, grid, branch.band_count)):
        block_hat = torch.fft.rfftn(block, dim=tuple(range(2, h.ndim)))
        profiles = [axis[n] for axis in kernel.frequency_profiles]
        for k, index in every_kept_mode(grid, branch.modes):
            block_kernel = kernel_at(kernel.channel_mixing, profiles, branch.modes, k)
            out_hat[index] += torch.einsum("bi,io->bo", block_hat[index], block_kernel)
    return irfftn_hermitian(out_hat, grid)


@pytest.mark.parametrize("grid, modes", [((16,), (6,)), ((12, 10), (7, 4)), ((6, 5, 4), (3, 4, 2))])
def test_the_paradifferential_branch_is_eq_2_block_by_block(grid, modes):
    torch.manual_seed(0)
    branch = ParadifferentialBranch(channels=3, modes=modes, rank=2, band_count=band_count(grid),
                                    inverse_fft=irfftn_hermitian).double()
    h = torch.randn(2, 3, *grid, dtype=torch.float64)
    with torch.no_grad():
        assert_within(branch(h), paradifferential_branch_per_block(branch, h))


def test_a_kernel_shared_by_every_block_reduces_the_branch_to_one_spectral_convolution_of_the_product():
    grid = (12, 12)
    torch.manual_seed(0)
    branch = ParadifferentialBranch(channels=3, modes=rfft_shape(grid), rank=2, band_count=band_count(grid),
                                    inverse_fft=irfftn_hermitian).double()
    single = FactorizedSpectralConv(3, branch.modes, rank=2, inverse_fft=irfftn_hermitian).double()
    with torch.no_grad():
        for shared, profiles in zip(single.frequency_profiles, branch.kernel.frequency_profiles):
            profiles.copy_(profiles[:1].clone().expand_as(profiles))
            shared.copy_(profiles[0])
        single.channel_mixing.copy_(branch.kernel.channel_mixing)
    h = torch.randn(2, 3, *grid, dtype=torch.float64)
    u, v = (irfftn_hermitian(factor, grid) for factor in branch.factor_split(h))
    torch.testing.assert_close(branch(h), single(u * v))


def conv1d_pointwise(layer: Pointwise, x: torch.Tensor) -> torch.Tensor:
    """The layer before it became a GEMM, kept as the reference."""
    return F.conv1d(x.flatten(2), layer.weight.unsqueeze(-1), layer.bias).unflatten(2, x.shape[2:])


def output_and_gradients(forward, layer: Pointwise, x: torch.Tensor, cotangent: torch.Tensor) -> list[torch.Tensor]:
    output = forward(x)
    return [output.detach(), *torch.autograd.grad(output, [x, *layer.parameters()], cotangent)]


@pytest.mark.parametrize("grid", [(16,), (8, 6), (4, 5, 3)])
@pytest.mark.parametrize("bias", [True, False])
def test_pointwise_matches_the_conv1d_it_replaced(grid, bias):
    """Only the summation order may differ, so float64 agrees to 1e-12 of the largest entry, gradients included."""
    torch.manual_seed(0)
    layer = Pointwise(5, 7, bias=bias).double()
    x = torch.randn(2, 5, *grid, dtype=torch.float64, requires_grad=True)
    cotangent = torch.randn(2, 7, *grid, dtype=torch.float64)
    gemm = output_and_gradients(layer, layer, x, cotangent)
    reference = output_and_gradients(lambda inputs: conv1d_pointwise(layer, inputs), layer, x, cotangent)
    for got, expected in zip(gemm, reference, strict=True):
        assert got.shape == expected.shape
        assert (got - expected).abs().max() <= 1e-12 * expected.abs().max()
