"""The paradifferential branch P_θ (Eq. 2): Bony's decomposition (Eq. 1) of the product of two learned factors (Eq. 4)
on Littlewood–Paley bands, each interaction through its own kernel (Eq. 3)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from parano.fourier import ModeWindow, frequency_profile, spatial_dims
from parano.inverse_fft import InverseFFT
from parano.layers import complex_normal
from parano.littlewood_paley import adjacent_band_sums, band_masks, low_pass_sums


class FactorSplit(nn.Module):
    """Eq. 4: ``û = W_1 ĥ`` and ``v̂ = W_2 ĥ``. Mixing channels in Fourier space keeps the band-limited support of h in
    both factors."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.weight = nn.Parameter(complex_normal((2 * channels, channels), 1.0 / math.sqrt(3 * channels)))

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        h_hat = torch.fft.rfftn(h, dim=spatial_dims(h, h.ndim - 2))
        split = torch.einsum("bi...,oi->bo...", h_hat, torch.view_as_complex(self.weight))
        return split[:, : self.channels], split[:, self.channels :]


def interaction_block_count(band_count: int) -> int:
    """R for every band, then LH and HL for the bands that have a lower band to pair with: the third on."""
    return band_count + 2 * (band_count - 2)


def interaction_products(u_hat: Tensor, v_hat: Tensor, masks: Tensor, grid: tuple[int, ...],
                         inverse_fft: InverseFFT) -> Tensor:
    """The physical products behind q̂^α_m (Eq. 1, Fig. 3), stacked along dim 2 in the order of
    ``interaction_block_count``. Over every block they sum to ``uv``."""
    u_bands = inverse_fft(u_hat.unsqueeze(2) * masks, grid)
    v_bands = inverse_fft(v_hat.unsqueeze(2) * masks, grid)
    remainder = u_bands * adjacent_band_sums(v_bands)
    low_high = low_pass_sums(u_bands) * v_bands[:, :, 2:]
    high_low = low_pass_sums(v_bands) * u_bands[:, :, 2:]
    return torch.cat([remainder, low_high, high_low], dim=2)


class FreeModesKernel(nn.Module):
    """Eq. 3: ``K^α_m[k] = Σ_r X^α_m[r, k_1] ... A[r]``, with one channel mixing A per layer shared by every block,
    and frequency profiles of its own for each block."""

    def __init__(self, *, blocks: int, channels: int, modes: Sequence[int], rank: int) -> None:
        super().__init__()
        # On a 2-D grid every kernel entry then has standard deviation 1 / sqrt(channels), whatever the rank.
        scale = rank ** (1 / 6)
        share = scale * (1.0 / rank) ** (1.0 / (1 + len(modes)))
        channel_mixing = complex_normal((rank, channels, channels), share / math.sqrt(channels))
        profiles = [[complex_normal((rank, m), share) for m in modes] for _ in range(blocks)]
        self.channel_mixing = nn.Parameter(channel_mixing)
        self.frequency_profiles = nn.ParameterList(nn.Parameter(torch.stack(axis)) for axis in zip(*profiles))

    def forward(self, blocks: Tensor, window: ModeWindow) -> Tensor:
        weighted = torch.einsum("bin...,nr...->bir...", blocks, frequency_profile(self.frequency_profiles, window))
        return torch.einsum("bir...,rio->bo...", weighted, torch.view_as_complex(self.channel_mixing))


class ParadifferentialBranch(nn.Module):
    """``P_θ = F⁻¹[Σ_m Σ_α K^α_m q̂^α_m]`` on the factors u and v of h."""

    def __init__(self, *, channels: int, modes: Sequence[int], rank: int, band_count: int,
                 inverse_fft: InverseFFT) -> None:
        super().__init__()
        self.modes = tuple(modes)
        self.band_count = band_count
        self.inverse_fft = inverse_fft
        self.factor_split = FactorSplit(channels)
        self.kernel = FreeModesKernel(blocks=interaction_block_count(band_count), channels=channels, modes=modes,
                                      rank=rank)
        self._masks: dict[tuple, Tensor] = {}

    def masks(self, grid: tuple[int, ...], device, dtype) -> Tensor:
        if (grid, device, dtype) not in self._masks:
            self._masks[grid, device, dtype] = band_masks(grid, self.band_count, device=device, dtype=dtype)
        return self._masks[grid, device, dtype]

    def forward(self, h: Tensor) -> Tensor:
        grid = tuple(h.shape[2:])
        u_hat, v_hat = self.factor_split(h)
        masks = self.masks(grid, u_hat.device, u_hat.real.dtype)
        products = interaction_products(u_hat, v_hat, masks, grid, self.inverse_fft)
        window = ModeWindow.of(grid, self.modes)
        kept = window.gather(torch.fft.rfftn(products, dim=spatial_dims(products, len(grid))))
        return self.inverse_fft(window.scatter(self.kernel(kept, window)), grid)
