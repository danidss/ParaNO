from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from parano.config import ParaNOConfig
from parano.inverse_fft import INVERSE_FFTS, InverseFFT
from parano.layers import Pointwise, RMSNorm, TimeEmbedding, grid_lattice
from parano.linear_branch import LinearBranch
from parano.paradifferential import ParadifferentialBranch

CALIBRATED_BRANCH_RATIO = 0.5  # Sec. A.2
CALIBRATION_GAIN_LIMITS = (1e-3, 1e3)  # Sec. A.2


class ParaLayer(nn.Module):
    """Eq. 6: ``h + GELU(c_S S_θ(Norm h) + c_P P_θ(Norm h))``."""

    def __init__(self, config: ParaNOConfig, inverse_fft: InverseFFT) -> None:
        super().__init__()
        width = config.width
        self.norm = RMSNorm(width)
        self.linear_branch = LinearBranch(width, config.linear_modes, config.linear_rank, inverse_fft)
        self.paradifferential_branch = ParadifferentialBranch(channels=width, modes=config.modes, rank=config.rank,
                                                              band_count=config.num_bands, inverse_fft=inverse_fft)
        self.linear_gate = nn.Parameter(torch.tensor(1.0))
        self.paradifferential_gate = nn.Parameter(torch.tensor(1.0))

    def branches(self, h: Tensor) -> tuple[Tensor, Tensor]:
        normalized = self.norm(h)
        return self.linear_branch(normalized), self.paradifferential_branch(normalized)

    def forward(self, h: Tensor) -> Tensor:
        return self._gated(h, *self.branches(h))

    @torch.no_grad()
    def calibrate(self, h: Tensor) -> Tensor:
        """Sets c_P so the paradifferential branch starts at a fixed fraction of the linear one, then both gates so the
        layer starts at unit gain, whatever the data's scale. Returns the calibrated layer's output."""
        linear, paradifferential = self.branches(h)
        self.linear_gate.fill_(1.0)
        ratio = CALIBRATED_BRANCH_RATIO * float(linear.norm()) / max(float(paradifferential.norm()), 1e-8)
        self.paradifferential_gate.fill_(ratio)
        low, high = CALIBRATION_GAIN_LIMITS
        gain = min(max(float(h.norm()) / max(float(self._gated(h, linear, paradifferential).norm()), 1e-8), low), high)
        self.linear_gate.mul_(gain)
        self.paradifferential_gate.mul_(gain)
        return self._gated(h, linear, paradifferential)

    def _gated(self, h: Tensor, linear: Tensor, paradifferential: Tensor) -> Tensor:
        return h + F.gelu(self.linear_gate * linear + self.paradifferential_gate * paradifferential)


class ParaNO(nn.Module):
    """Fig. 4."""

    def __init__(self, config: ParaNOConfig) -> None:
        super().__init__()
        self.config = config
        coordinate_channels = len(config.grid) if config.grid_coordinates else 0
        self.lift = Pointwise(config.in_channels + coordinate_channels, config.width)
        self.time_embedding = TimeEmbedding(config.width, config.time_steps) if config.time_steps else None
        inverse_fft = INVERSE_FFTS[config.inverse_fft]
        self.layers = nn.ModuleList(ParaLayer(config, inverse_fft) for _ in range(config.depth))
        self.project = Pointwise(config.width, config.out_channels)

    def forward(self, x: Tensor, t: Tensor | None = None) -> Tensor:
        if self.time_embedding is not None and t is None:
            queries = range(self.config.time_steps)
            return torch.cat([self(x, torch.full((len(x),), q, device=x.device)) for q in queries], dim=1)
        h = self._lift(x, t)
        for layer in self.layers:
            h = layer(h)
        return self.project(h)

    @torch.no_grad()
    def calibrate(self, x: Tensor, t: Tensor | None = None) -> None:
        """Branch calibration on a batch (Sec. A.2), layer by layer on the calibrated layers' outputs."""
        h = self._lift(x, t)
        for layer in self.layers:
            h = layer.calibrate(h)

    def _lift(self, x: Tensor, t: Tensor | None) -> Tensor:
        config = self.config
        if x.ndim != 2 + len(config.grid) or x.shape[1] != config.in_channels:
            raise ValueError(f"Expected (batch, {config.in_channels}, <{len(config.grid)} axes>); got {tuple(x.shape)}.")
        if (self.time_embedding is None) != (t is None):
            raise ValueError("Time queries are required exactly when the model has time_steps.")
        h = self.lift(_with_grid_coordinates(x) if config.grid_coordinates else x)
        if self.time_embedding is None:
            return h
        return h + self.time_embedding(t.to(x.device)).view(*h.shape[:2], *([1] * (h.ndim - 2)))


def _with_grid_coordinates(x: Tensor) -> Tensor:
    lattice = grid_lattice(x.shape[2:], dtype=x.dtype, device=x.device)
    return torch.cat([x, lattice.expand(len(x), *lattice.shape)], dim=1)
