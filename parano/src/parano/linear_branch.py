"""The linear branch S_θ of Eq. 5."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from parano.fourier import ModeWindow, frequency_profile, spatial_dims
from parano.inverse_fft import InverseFFT
from parano.layers import Pointwise, complex_normal


class FactorizedSpectralConv(nn.Module):
    """F⁻¹[K_lin ĥ], with K_lin factorised as Eq. 3 factorises a paraproduct kernel:
    ``K_lin[k] = Σ_r X_1[r, k_1] ... X_d[r, k_d] A[r]``."""

    def __init__(self, channels: int, modes: Sequence[int], rank: int, inverse_fft: InverseFFT) -> None:
        super().__init__()
        self.modes = tuple(modes)
        self.inverse_fft = inverse_fft
        # Spread over the 1 + d factors, so every kernel entry has standard deviation 1 / sqrt(rank * channels).
        share = (1.0 / rank) ** (1.0 / (1 + len(modes)))
        self.channel_mixing = nn.Parameter(complex_normal((rank, channels, channels), share / math.sqrt(channels)))
        self.frequency_profiles = nn.ParameterList(nn.Parameter(complex_normal((rank, m), share)) for m in self.modes)

    def forward(self, h: Tensor) -> Tensor:
        grid = tuple(h.shape[2:])
        window = ModeWindow.of(grid, self.modes)
        kept = window.gather(torch.fft.rfftn(h, dim=spatial_dims(h, len(grid))))
        weighted = torch.einsum("bi...,r...->bir...", kept, frequency_profile(self.frequency_profiles, window))
        mixed = torch.einsum("bir...,rio->bo...", weighted, torch.view_as_complex(self.channel_mixing))
        return self.inverse_fft(window.scatter(mixed), grid)


class LinearBranch(nn.Module):
    """``S_θ(h) = W_loc h + F⁻¹[K_lin ĥ] + b``, with no activation, so the branch stays a linear surrogate."""

    def __init__(self, width: int, modes: Sequence[int], rank: int, inverse_fft: InverseFFT) -> None:
        super().__init__()
        self.spectral = FactorizedSpectralConv(width, modes, rank, inverse_fft)
        self.local = Pointwise(width, width)

    def forward(self, h: Tensor) -> Tensor:
        return self.spectral(h) + self.local(h)
