import math

import pytest
import torch

from nl6.spectral import (Grid, band_amplitude, dealias_mask, etdrk4_coefficients, generator, integrate_samples, octave_bands,
                          octave_errors, octave_fractions, pad, random_field, record_schedule, resize, rk4, truncate,
                          truncation_tail)


def test_generators_are_reproducible_and_keyed():
    assert torch.equal(torch.rand(4, generator=generator(0, 1)), torch.rand(4, generator=generator(0, 1)))
    assert not torch.equal(torch.rand(4, generator=generator(0, 1)), torch.rand(4, generator=generator(0, 2)))


def test_random_fields_do_not_depend_on_the_batch():
    amplitude = band_amplitude(Grid(16).k_abs, peak=3.0, width=1.0, k_min=1.0, k_max=5.0)
    pair = random_field(amplitude, [generator(0, 0), generator(0, 1)])
    torch.testing.assert_close(pair[1], random_field(amplitude, [generator(0, 1)])[0], rtol=0, atol=0)


def test_padding_then_truncating_returns_a_band_limited_field():
    amplitude = band_amplitude(Grid(16).k_abs, peak=3.0, width=1.0, k_min=1.0, k_max=5.0)
    field = random_field(amplitude, [generator(0, 0), generator(0, 1)])
    torch.testing.assert_close(truncate(pad(field, 32), 16), field, rtol=0, atol=1e-12)
    torch.testing.assert_close(resize(resize(field, 64), 16), field, rtol=0, atol=1e-12)


def test_truncation_keeps_modes_below_the_coarse_nyquist_and_drops_its_shell():
    x = torch.arange(32, dtype=torch.float64) * 2 * math.pi / 32
    coarse = torch.arange(16, dtype=torch.float64) * 2 * math.pi / 16
    kept = torch.cos(7 * x)[None, :, None].expand(1, 32, 32)
    torch.testing.assert_close(truncate(kept, 16), torch.cos(7 * coarse)[None, :, None].expand(1, 16, 16), rtol=0, atol=1e-12)
    assert truncate(torch.cos(8 * x)[None, :, None].expand(1, 32, 32), 16).abs().max() < 1e-12
    mixed = (torch.cos(3 * x) + 0.1 * torch.cos(12 * x))[None, :, None].expand(1, 32, 32)
    assert float(truncation_tail(mixed, 16)) == pytest.approx(0.01 / 1.01, rel=1e-10)


def square_mask(n, widest):
    axis = (torch.fft.fftfreq(n, d=1.0 / n).abs() <= widest).double()
    return axis[:, None] * axis[None, :]


def aliasing_error(mask):
    n = mask.shape[-1]
    g = torch.Generator().manual_seed(0)
    u, v = (torch.fft.ifft2(mask * torch.fft.fft2(torch.randn(1, n, n, generator=g, dtype=torch.float64))).real for _ in range(2))
    exact = truncate(pad(u, 2 * n) * pad(v, 2 * n), n)
    return float((mask * (torch.fft.fft2(u * v) - torch.fft.fft2(exact))).abs().max())


def test_dealiasing_keeps_the_most_modes_whose_products_do_not_alias():
    n = 16
    widest = int(torch.fft.fftfreq(n, d=1.0 / n)[dealias_mask((n,)) > 0].abs().max())
    assert aliasing_error(dealias_mask((n, n))) < 1e-12
    assert aliasing_error(square_mask(n, widest + 1)) > 1e-3


def test_rk4_integrates_exponential_decay():
    state = (torch.ones(1, dtype=torch.float64),)
    for _ in range(10):
        state = rk4(state, dt=0.1, rhs=lambda s: (-s[0],))
    assert abs(float(state[0]) - math.exp(-1)) < 1e-6


def test_etdrk4_is_exact_for_a_linear_problem_with_constant_forcing():
    linear = torch.tensor([-50.0, -1.0, 0.0, 0.3], dtype=torch.float64)
    dt, forcing = 0.1, 2.0
    exp_full, _, _, f1, f2, f3 = etdrk4_coefficients(linear, dt)
    step = exp_full + forcing * (f1 + 4 * f2 + f3)
    safe = torch.where(linear == 0, torch.ones_like(linear), linear)
    exact = torch.where(linear == 0, 1 + forcing * dt * torch.ones_like(linear),
                        torch.exp(linear * dt) + forcing * (torch.exp(linear * dt) - 1) / safe)
    torch.testing.assert_close(step.real, exact, rtol=1e-10, atol=1e-12)


def test_quadrature_is_exact_for_cubics_with_odd_and_even_interval_counts():
    for intervals in (6, 25):
        t = torch.linspace(0, 1, intervals + 1, dtype=torch.float64)
        assert float(integrate_samples(t**3 - t, 1.0 / intervals)) == pytest.approx(0.25 - 0.5, abs=1e-14)


def test_octaves_partition_the_spectrum_and_score_errors_by_band():
    field = random_field(band_amplitude(Grid(32).k_abs, peak=4.0, width=4.0, k_min=1.0, k_max=15.0), [generator(0, 0)])
    assert float(octave_fractions(field).sum()) == pytest.approx(1.0, abs=1e-12)
    assert octave_bands(32)[0] == (1, 2)
    energetic = octave_errors(1.1 * field, field)[:, :4]
    torch.testing.assert_close(energetic, torch.full_like(energetic, 0.1), rtol=1e-10, atol=0)


def test_octaves_partition_every_nonzero_mode():
    noise = torch.randn(1, 32, 32, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    assert float(octave_fractions(noise - noise.mean()).sum()) == pytest.approx(1.0, abs=1e-12)


def test_record_schedule_requires_whole_multiples():
    assert record_schedule(1.2, 0.01, 0.06) == (120, 6, 20)
    with pytest.raises(ValueError):
        record_schedule(1.0, 0.03, 0.05)
