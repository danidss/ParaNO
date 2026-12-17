from __future__ import annotations

import warnings
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR


@dataclass(frozen=True)
class Recipe:
    """Tab. A1's defaults. ``rollout_chunk`` only bounds memory."""

    epochs: int = 500
    batch_size: int = 8
    lr: float = 2e-3
    weight_decay: float = 1e-5
    calibrate: bool = True
    rollout_chunk: int | None = None

    def optimizer(self, parameters: Iterable[nn.Parameter], steps_per_epoch: int, *,
                  completed_steps: int = 0) -> tuple[AdamW, OneCycleLR]:
        """The schedule steps once per batch, so it needs the batches of an epoch. ``completed_steps`` positions it
        for a resumed run: OneCycle's rate and momentum are closed-form in the step, so stepping a fresh schedule
        there gives the uninterrupted run's values, from this recipe rather than a saved one."""
        optimizer = torch.optim.AdamW(parameters, lr=self.lr, weight_decay=self.weight_decay)
        scheduler = OneCycleLR(optimizer, max_lr=self.lr, total_steps=self.epochs * steps_per_epoch)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", r"Detected call of `lr_scheduler\.step\(\)` before `optimizer\.step\(\)`")
            for _ in range(completed_steps):
                scheduler.step()
        return optimizer, scheduler
