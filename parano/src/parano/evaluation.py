"""Evaluation takes its batches in dataset order by slicing, so it draws no random number and leaves training's random
streams where they were."""

from __future__ import annotations

import warnings
from collections.abc import Iterator

import torch
from torch import Tensor, nn
from torch.utils.data import Dataset


def relative_l2(prediction: Tensor, target: Tensor) -> Tensor:
    """In the precision it is given, since it is also the training loss; evaluation gives it float64."""
    dims = tuple(range(1, prediction.ndim))
    return torch.linalg.vector_norm(prediction - target, dim=dims) / torch.linalg.vector_norm(target, dim=dims)


@torch.no_grad()
def relative_errors(model: nn.Module, dataset: Dataset, *, batch_size: int = 16) -> Tensor:
    """One float64 error per sample, in dataset order, so a sample is named by its position in the dataset."""
    return torch.cat([relative_l2(prediction.flatten(1).double(), targets.flatten(1).double())
                      for prediction, targets in _predictions(model, dataset, batch_size)])


def evaluate(model: nn.Module, dataset: Dataset, *, batch_size: int = 16) -> float:
    return float(relative_errors(model, dataset, batch_size=batch_size).mean())


@torch.no_grad()
def predict(model: nn.Module, dataset: Dataset, *, batch_size: int = 16) -> Tensor:
    return torch.cat([prediction for prediction, _ in _predictions(model, dataset, batch_size)])


def _predictions(model: nn.Module, dataset: Dataset, batch_size: int) -> Iterator[tuple[Tensor, Tensor]]:
    """The inputs go to the model's device, so a model never runs where its weights are not."""
    device = _device_of(model)
    _warn_unless_ieee_fp32(device)
    model.eval()
    for start in range(0, len(dataset), batch_size):
        inputs, targets = dataset[start : start + batch_size]
        yield dataset.protocol.predict(model, inputs.to(device)).cpu(), targets


def _device_of(model: nn.Module) -> torch.device:
    return next(model.parameters(), torch.empty(0)).device


def _warn_unless_ieee_fp32(device: torch.device) -> None:
    """Reduced-precision matmuls or autocast move a model's errors away from the IEEE fp32 ones its records hold.
    Python shows a warning once per place it is raised from, so this warns once."""
    reasons = []
    if (precision := _fp32_matmul_precision(device)) != "ieee":
        reasons.append(f"fp32 matmul precision is {precision!r}")
    if torch.is_autocast_enabled(device.type):
        reasons.append("autocast is on")
    if reasons:
        warnings.warn(f"Evaluating on {device.type} while {' and '.join(reasons)}: errors may differ from those "
                      "computed in IEEE fp32.", stacklevel=2)


def _fp32_matmul_precision(device: torch.device) -> str:
    backend = torch.backends.cuda.matmul if device.type == "cuda" else getattr(torch.backends.mkldnn, "matmul", None)
    precision = getattr(backend, "fp32_precision", None)
    if precision is None:  # PyTorch before 2.9 keeps one setting for every backend
        precision = torch.get_float32_matmul_precision()
    return "ieee" if precision in ("none", "highest") else precision
