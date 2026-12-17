"""References: the CPU's ``irfftn``, which keeps each self-conjugate column's Hermitian part and is what every call site
ran before the conventions existed; and the half-length complex FFT algorithm, whose packing is the reading the
``nl6/hyp`` and ``the_well/shear_flow`` checkpoints were trained with."""

import math

import pytest
import torch

from parano import ParaNO, ParaNOConfig
from parano.inverse_fft import INVERSE_FFTS, irfftn_hermitian, irfftn_packed


def random_spectrum(*shape):
    """Random complex entries, so the self-conjugate columns are not Hermitian."""
    return torch.randn(*shape, dtype=torch.complex128, generator=torch.Generator().manual_seed(0))


def cpu_irfftn(spectrum, grid):
    return torch.fft.irfftn(spectrum, s=grid, dim=tuple(range(-len(grid), 0)))


def zero_padded(spectrum, half):
    full = spectrum.new_zeros(*spectrum.shape[: -len(half)], *half)
    full[(..., *(slice(0, n) for n in spectrum.shape[-len(half):]))] = spectrum
    return full


def half_length_inverse(half_spectrum):
    """The inverse real FFT of length 2m through one complex inverse FFT of length m, whose real and imaginary parts are
    the even and odd samples. It reads only the half-spectrum, so it alone fixes what non-Hermitian columns mean."""
    m = half_spectrum.shape[-1] - 1
    ahead = half_spectrum[..., :m]
    mirrored = half_spectrum.flip(-1)[..., :m].conj()
    twiddle = torch.exp(1j * math.pi * torch.arange(m, dtype=torch.float64) / m)
    even, odd = ahead + mirrored, (ahead - mirrored) * twiddle
    samples = torch.fft.ifft(even + 1j * odd, dim=-1) / 2
    return torch.stack([samples.real, samples.imag], dim=-1).flatten(-2)


def assert_within(got, expected, tolerance=1e-12):
    assert (got - expected).abs().max() <= tolerance * expected.abs().max()


@pytest.mark.parametrize("grid, stored", [((8,), (5,)), ((6, 8), (6, 5)), ((6, 7), (6, 4)), ((4, 6, 8), (3, 6, 4))])
def test_hermitian_equals_the_cpu_irfftn(grid, stored):
    spectrum = random_spectrum(2, *stored)
    assert_within(irfftn_hermitian(spectrum, grid), cpu_irfftn(spectrum, grid))


def test_packed_equals_the_half_length_algorithm_in_one_dimension():
    spectrum = random_spectrum(3, 9)
    assert_within(irfftn_packed(spectrum, (16,)), half_length_inverse(spectrum))


@pytest.mark.parametrize("stored", [(6, 5), (4, 3)])
def test_packed_equals_the_half_length_algorithm_row_by_row(stored):
    spectrum = random_spectrum(2, *stored)
    rows = torch.fft.ifft(zero_padded(spectrum, (6, 5)), dim=-2)
    assert_within(irfftn_packed(spectrum, (6, 8)), half_length_inverse(rows))


def test_conventions_agree_on_hermitian_input():
    field = torch.randn(2, 6, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    spectrum = torch.fft.rfftn(field, dim=(-2, -1))
    for inverse_fft in INVERSE_FFTS.values():
        assert_within(inverse_fft(spectrum, (6, 8)), field)


def test_packed_refuses_an_odd_last_axis():
    with pytest.raises(ValueError):
        irfftn_packed(random_spectrum(6, 4), (6, 7))


@pytest.mark.parametrize("inverse_fft", INVERSE_FFTS.values())
def test_gradients(inverse_fft):
    spectrum = random_spectrum(3, 3).requires_grad_()
    assert torch.autograd.gradcheck(lambda s: inverse_fft(s, (4, 4)), (spectrum,))


def tiny_config(**overrides):
    return ParaNOConfig(in_channels=2, out_channels=1, grid=(8, 8), width=4, depth=2, rank=2, linear_rank=2,
                        **overrides)


def use_inverse_fft(model, inverse_fft):
    for module in model.modules():
        if hasattr(module, "inverse_fft"):
            module.inverse_fft = inverse_fft


def test_the_model_resolves_its_convention():
    model = ParaNO(tiny_config(inverse_fft="packed"))
    assert {module.inverse_fft for module in model.modules() if hasattr(module, "inverse_fft")} == {irfftn_packed}


def test_the_hermitian_model_computes_the_function_of_the_cpu_irfftn():
    torch.manual_seed(0)
    model = ParaNO(tiny_config()).double()
    x = torch.randn(2, 2, 8, 8, dtype=torch.float64)
    hermitian = model(x)
    use_inverse_fft(model, cpu_irfftn)
    assert_within(hermitian, model(x))
