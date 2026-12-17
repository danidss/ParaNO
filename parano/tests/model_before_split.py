"""The model as ``spectral.py``, ``paraproduct.py``, ``layers.py`` and ``model.py`` computed it before the modules were
split by paper object, kept verbatim as the reference that the split preserves the function. ``Pointwise``, ``RMSNorm``
and ``TimeEmbedding`` did not change, so they are imported."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from parano.config import ParaNOConfig
from parano.inverse_fft import INVERSE_FFTS, InverseFFT
from parano.layers import Pointwise, RMSNorm, TimeEmbedding

TRANSITION = 9 / 16  # Fraction of its cutoff at which each low-pass filter starts to roll off.


def rfft_shape(shape: Sequence[int]) -> tuple[int, ...]:
    return (*shape[:-1], shape[-1] // 2 + 1)


def spatial_dims(x: Tensor, count: int) -> tuple[int, ...]:
    return tuple(range(x.ndim - count, x.ndim))


def wavenumbers(shape: Sequence[int], *, device=None, dtype=torch.float64) -> Tensor:
    axes = []
    for axis, n in enumerate(shape):
        if axis == len(shape) - 1:
            axes.append(torch.arange(n // 2 + 1, device=device, dtype=dtype))
        else:
            k = torch.arange(n, device=device, dtype=dtype)
            axes.append(torch.where(k < (n + 1) // 2, k, k - n))
    return torch.sqrt(sum(g**2 for g in torch.meshgrid(*axes, indexing="ij")))


def complex_normal(shape: Sequence[int], std: float) -> Tensor:
    return torch.randn(*shape, 2) * (std / math.sqrt(2))


@dataclass(frozen=True)
class Window:
    """Storage order: on each axis the first ``ahead`` rfft coefficients, then the last ``behind``; ``zero`` is the stored entry of
    wavenumber 0."""

    shape: tuple[int, ...]
    ahead: tuple[int, ...]
    behind: tuple[int, ...]
    zero: tuple[int, ...]

    @property
    def size(self) -> tuple[int, ...]:
        return tuple(a + b for a, b in zip(self.ahead, self.behind))

    def positions(self, axis: int) -> list[int]:
        n = rfft_shape(self.shape)[axis]
        return [*range(self.ahead[axis]), *range(n - self.behind[axis], n)]


def make_window(shape: Sequence[int], modes: Sequence[int]) -> Window:
    ahead, behind, zero = [], [], []
    for axis, (n, m) in enumerate(zip(shape, modes)):
        last = axis == len(shape) - 1
        ahead.append(min(m, n // 2 + 1) if last else min(m - m // 2, (n + 1) // 2))
        behind.append(0 if last else min(m // 2, n // 2))
        zero.append(0 if last else m // 2)
    return Window(tuple(shape), tuple(ahead), tuple(behind), tuple(zero))


def _moved_axes(x: Tensor, window: Window):
    first = x.ndim - len(window.shape)
    for axis, (ahead, behind, n) in enumerate(zip(window.ahead, window.behind, rfft_shape(window.shape))):
        if ahead + behind < n:
            yield first + axis, ahead, behind, n


def gather(x_hat: Tensor, window: Window) -> Tensor:
    """A view unless an axis keeps both of its ends, so most windows move no data."""
    for dim, ahead, behind, n in _moved_axes(x_hat, window):
        head = x_hat.narrow(dim, 0, ahead)
        x_hat = torch.cat([head, x_hat.narrow(dim, n - behind, behind)], dim=dim) if behind else head
    return x_hat


def scatter(x_low: Tensor, window: Window) -> Tensor:
    for dim, ahead, behind, n in _moved_axes(x_low, window):
        gap = list(x_low.shape)
        gap[dim] = n - ahead - behind
        pieces = [x_low.narrow(dim, 0, ahead), x_low.new_zeros(gap), x_low.narrow(dim, ahead, behind)]
        x_low = torch.cat(pieces, dim=dim)
    return x_low


def envelope(factors: Sequence[Tensor], window: Window) -> Tensor:
    out = None
    for axis, factor in enumerate(factors):
        stored, zero, behind = torch.view_as_complex(factor), window.zero[axis], window.behind[axis]
        piece = stored[..., zero : zero + window.ahead[axis]]
        if behind:
            piece = torch.cat([piece, stored[..., zero - behind : zero]], dim=-1)
        shape = [*piece.shape[:-1]] + [1] * len(factors)
        shape[piece.ndim - 1 + axis] = piece.shape[-1]
        out = piece.reshape(shape) if out is None else out * piece.reshape(shape)
    return out


class Windowed(nn.Module):
    def __init__(self, modes: Sequence[int]) -> None:
        super().__init__()
        self.modes = tuple(modes)
        self._windows: dict[tuple, Window] = {}

    def window(self, shape: tuple[int, ...]) -> Window:
        if shape not in self._windows:
            self._windows[shape] = make_window(shape, self.modes)
        return self._windows[shape]


class SpectralConv(Windowed):
    """Spectral convolution with kernel ``K[i, o, k] = sum_r A[r, i, o] X_1[r, k_1] ... X_d[r, k_d]``."""

    def __init__(self, channels: int, modes: Sequence[int], rank: int, inverse_fft: InverseFFT) -> None:
        super().__init__(modes)
        self.inverse_fft = inverse_fft
        share = (1.0 / rank) ** (1.0 / (1 + len(modes)))
        self.core = nn.Parameter(complex_normal((rank, channels, channels), share / math.sqrt(channels)))
        self.factors = nn.ParameterList(nn.Parameter(complex_normal((rank, m), share)) for m in self.modes)

    def forward(self, x: Tensor) -> Tensor:
        shape = tuple(x.shape[2:])
        dims = spatial_dims(x, len(shape))
        window = self.window(shape)
        low = gather(torch.fft.rfftn(x, dim=dims), window)
        weighted = torch.einsum("bi...,r...->bir...", low, envelope(self.factors, window))
        out = torch.einsum("bir...,rio->bo...", weighted, torch.view_as_complex(self.core))
        return self.inverse_fft(scatter(out, window), shape)


def low_pass(radius: Tensor, j: int) -> Tensor:
    if j < 0:
        return torch.zeros_like(radius)
    position = radius / (2.0**j * (1 - TRANSITION) + 1e-8) - TRANSITION / (1 - TRANSITION)
    return torch.cos(math.pi / 2 * position.clamp(0.0, 1.0)) ** 2


def band_masks(shape: Sequence[int], num_bands: int, *, device=None, dtype=torch.float32) -> Tensor:
    radius = wavenumbers(shape, device=device, dtype=torch.float64)
    lows = [low_pass(radius, j) for j in range(-1, num_bands - 1)]
    bands = [upper - lower for lower, upper in zip(lows, lows[1:])] + [1 - lows[-1]]
    return torch.stack(bands).to(dtype)


def telescope(bands: Tensor) -> Tensor:
    """Only the bands the paraproduct pairs: the third on."""
    return torch.cumsum(bands[:, :, :-2], dim=2)


def neighbourhood(bands: Tensor) -> Tensor:
    zero = torch.zeros_like(bands[:, :, :1])
    return bands + torch.cat([bands[:, :, 1:], zero], dim=2) + torch.cat([zero, bands[:, :, :-1]], dim=2)


class KernelBank(nn.Module):
    def __init__(self, *, blocks: int, channels: int, modes: Sequence[int], rank: int, scale: float) -> None:
        super().__init__()
        share = scale * (1.0 / rank) ** (1.0 / (1 + len(modes)))
        core = complex_normal((rank, channels, channels), share / math.sqrt(channels))
        factors = [[complex_normal((rank, m), share) for m in modes] for _ in range(blocks)]
        self.core = nn.Parameter(core.unsqueeze(0))  # a leading axis of one keeps the parano/1 checkpoint layout
        self.factors = nn.ParameterList(nn.Parameter(torch.stack(axis)) for axis in zip(*factors))

    def forward(self, x_low: Tensor, window: Window) -> Tensor:
        weighted = torch.einsum("bin...,nr...->bir...", x_low, envelope(self.factors, window))
        return torch.einsum("bir...,rio->bo...", weighted, torch.view_as_complex(self.core)[0])


class Paraproduct(Windowed):
    """``T_{u1} u2 + T_{u2} u1 + R(u1, u2)``; kernel order is remainder, low-high, high-low."""

    def __init__(self, *, channels: int, modes: Sequence[int], rank: int, num_bands: int,
                 inverse_fft: InverseFFT) -> None:
        super().__init__(modes)
        self.num_bands = num_bands
        self.inverse_fft = inverse_fft
        self.bank = KernelBank(blocks=num_bands + 2 * (num_bands - 2), channels=channels, modes=modes, rank=rank,
                               scale=rank ** (1 / 6))
        self._masks: dict[tuple, Tensor] = {}

    def masks(self, shape: tuple[int, ...], device, dtype) -> Tensor:
        if (shape, device, dtype) not in self._masks:
            self._masks[shape, device, dtype] = band_masks(shape, self.num_bands, device=device, dtype=dtype)
        return self._masks[shape, device, dtype]

    def products(self, u1_hat: Tensor, u2_hat: Tensor, shape: tuple[int, ...]) -> Tensor:
        masks = self.masks(shape, u1_hat.device, u1_hat.real.dtype)
        a = self.inverse_fft(u1_hat.unsqueeze(2) * masks, shape)
        b = self.inverse_fft(u2_hat.unsqueeze(2) * masks, shape)
        return torch.cat([a * neighbourhood(b), telescope(a) * b[:, :, 2:], telescope(b) * a[:, :, 2:]], dim=2)

    def forward(self, u1_hat: Tensor, u2_hat: Tensor, shape: tuple[int, ...]) -> Tensor:
        products = self.products(u1_hat, u2_hat, shape)
        window = self.window(shape)
        low = gather(torch.fft.rfftn(products, dim=spatial_dims(products, len(shape))), window)
        out = scatter(self.bank(low, window), window)
        return self.inverse_fft(out, shape)


class ComplexSplit(nn.Module):
    """``u1 = W_1 F(f)`` and ``u2 = W_2 F(f)`` with complex channel-mixing matrices."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.weight = nn.Parameter(complex_normal((2 * channels, channels), 1.0 / math.sqrt(3 * channels)))

    def forward(self, f: Tensor) -> tuple[Tensor, Tensor]:
        f_hat = torch.fft.rfftn(f, dim=spatial_dims(f, f.ndim - 2))
        split = torch.einsum("bi...,oi->bo...", f_hat, torch.view_as_complex(self.weight))
        return split[:, : self.channels], split[:, self.channels :]


CALIBRATED_BRANCH_RATIO = 0.5  # Sec. A.2


class ParaLayer(nn.Module):
    """``u + GELU(c_S S(f) + c_P P(USplit(f)))`` with ``f = RMSNorm(u)``, ``S f = K f + W f + b`` and ``P`` the paraproduct."""

    def __init__(self, config: ParaNOConfig, inverse_fft: InverseFFT) -> None:
        super().__init__()
        width = config.width
        self.norm = RMSNorm(width)
        self.spectral = SpectralConv(width, config.linear_modes, config.linear_rank, inverse_fft)
        self.pointwise = Pointwise(width, width)
        self.usplit = ComplexSplit(width)
        self.paraproduct = Paraproduct(channels=width, modes=config.modes, rank=config.rank,
                                       num_bands=config.num_bands, inverse_fft=inverse_fft)
        self.linear_scale = nn.Parameter(torch.tensor(1.0))
        self.nonlinear_scale = nn.Parameter(torch.tensor(1.0))

    def branches(self, u: Tensor) -> tuple[Tensor, Tensor]:
        f = self.norm(u)
        return self.spectral(f) + self.pointwise(f), self.paraproduct(*self.usplit(f), tuple(u.shape[2:]))

    def forward(self, u: Tensor) -> Tensor:
        linear, nonlinear = self.branches(u)
        return u + F.gelu(self.linear_scale * linear + self.nonlinear_scale * nonlinear)


class ParaNO(nn.Module):
    def __init__(self, config: ParaNOConfig) -> None:
        super().__init__()
        self.config = config
        self.lift = Pointwise(config.in_channels, config.width)
        self.time = TimeEmbedding(config.width, config.time_steps) if config.time_steps else None
        inverse_fft = INVERSE_FFTS[config.inverse_fft]
        self.layers = nn.ModuleList(ParaLayer(config, inverse_fft) for _ in range(config.depth))
        self.project = Pointwise(config.width, config.out_channels)

    def forward(self, x: Tensor, t: Tensor | None = None) -> Tensor:
        if self.time is not None and t is None:
            queries = range(self.config.time_steps)
            return torch.cat([self(x, torch.full((len(x),), q, device=x.device)) for q in queries], dim=1)
        v = self._lift(x, t)
        for layer in self.layers:
            v = layer(v)
        return self.project(v)

    @torch.no_grad()
    def calibrate(self, x: Tensor, t: Tensor | None = None) -> None:
        """Branch calibration on a batch: each layer's ``c_P`` and ``c_S`` are set so the paradifferential branch
        starts at a fixed fraction of the linear one and the layer at unit gain, whatever the data's scale."""
        v = self._lift(x, t)
        for layer in self.layers:
            linear, nonlinear = layer.branches(v)
            layer.linear_scale.fill_(1.0)
            ratio = CALIBRATED_BRANCH_RATIO * float(linear.norm()) / max(float(nonlinear.norm()), 1e-8)
            layer.nonlinear_scale.fill_(ratio)
            out = v + F.gelu(layer.linear_scale * linear + layer.nonlinear_scale * nonlinear)
            gain = min(max(float(v.norm()) / max(float(out.norm()), 1e-8), 1e-3), 1e3)
            layer.linear_scale.mul_(gain)
            layer.nonlinear_scale.mul_(gain)
            v = v + F.gelu(layer.linear_scale * linear + layer.nonlinear_scale * nonlinear)

    def _lift(self, x: Tensor, t: Tensor | None) -> Tensor:
        config = self.config
        if x.ndim != 2 + len(config.grid) or x.shape[1] != config.in_channels:
            raise ValueError(f"Expected (batch, {config.in_channels}, <{len(config.grid)} axes>); got {tuple(x.shape)}.")
        if (self.time is None) != (t is None):
            raise ValueError("Time queries are required exactly when the model has time_steps.")
        v = self.lift(x)
        if self.time is None:
            return v
        return v + self.time(t.to(x.device)).view(*v.shape[:2], *([1] * (v.ndim - 2)))
