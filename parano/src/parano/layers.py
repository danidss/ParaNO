from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn


def complex_normal(shape: Sequence[int], std: float) -> Tensor:
    """A complex normal of standard deviation ``std``, its variance split evenly between the parts of a real
    ``(..., 2)`` view."""
    return torch.randn(*shape, 2) * (std / math.sqrt(2))


class RMSNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: Tensor) -> Tensor:
        scale = x.pow(2).mean(dim=1, keepdim=True).add(self.eps).rsqrt()
        return x * scale * self.weight.view(1, -1, *([1] * (x.ndim - 2)))


class Pointwise(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        # A matmul, not a convolution: under PyTorch's defaults a matmul is IEEE fp32 on every device, a cuDNN
        # convolution is not.
        mixed = self.weight @ x.flatten(2)
        if self.bias is not None:
            mixed = mixed + self.bias.unsqueeze(-1)
        return mixed.unflatten(2, x.shape[2:])


def grid_lattice(grid: Sequence[int], *, dtype: torch.dtype = torch.float32, device=None) -> Tensor:
    axes = (torch.linspace(0.0, 1.0, n, dtype=dtype, device=device) for n in grid)
    return torch.stack(torch.meshgrid(*axes, indexing="ij"))


class TimeEmbedding(nn.Module):
    def __init__(self, width: int, steps: int) -> None:
        super().__init__()
        self.width = width
        self.steps = steps
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t: Tensor) -> Tensor:
        """In the weights' dtype, so that a float64 model is float64 throughout."""
        dtype, half = self.mlp[0].weight.dtype, self.width // 2
        frequencies = torch.exp(-math.log(1e4) * torch.arange(half, dtype=dtype, device=t.device) / max(half, 1))
        angles = (t.to(dtype) / max(self.steps - 1, 1))[:, None] * frequencies[None, :]
        embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        if self.width % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return self.mlp(embedding)
