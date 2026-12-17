"""Which weights a run keeps. The choice is made on the validation split alone, never on a test split."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from torch import Tensor, nn

Keep = Literal["best_valid", "last"] | int


def resolve_keep(keep: Sequence[Keep] | None, *, has_valid: bool, epochs: int) -> tuple[Keep, ...]:
    """Checked before the first epoch, so a mistaken entry fails at once rather than after training."""
    if keep is None:
        return ("best_valid",) if has_valid else ("last",)
    if isinstance(keep, str):
        raise ValueError(f"keep takes a sequence of entries, such as ({keep!r},).")
    keep = tuple(keep)
    if not keep:
        raise ValueError("keep needs at least one entry: fit loads the first one's weights.")
    for entry in keep:
        _check_entry(entry, has_valid=has_valid, epochs=epochs)
    if len(set(keep)) != len(keep):
        raise ValueError(f"keep names an entry twice: {keep}.")
    return keep


def _check_entry(entry: Keep, *, has_valid: bool, epochs: int) -> None:
    if entry == "last":
        return
    if entry == "best_valid":
        if not has_valid:
            raise ValueError('keep="best_valid" needs a validation split: pass valid=.')
        return
    if isinstance(entry, bool) or not isinstance(entry, int):
        raise ValueError(f'keep takes "best_valid", "last" and epoch numbers, not {entry!r}.')
    if not 1 <= entry <= epochs:
        raise ValueError(f"keep names epoch {entry}, outside the run's epochs 1..{epochs}.")


class KeptWeights:
    """Copies on the CPU, so keeping weights costs no device memory. ``best_valid`` moves only on a strictly lower
    error, so the earliest epoch wins a tie."""

    def __init__(self, keep: tuple[Keep, ...], epochs: int) -> None:
        self.keep = keep
        self.epochs = epochs
        self.weights: dict[Keep, dict[str, Tensor]] = {}
        self.kept_epochs: dict[Keep, int] = {}
        self.best_valid_error = math.inf

    def offer(self, epoch: int, model: nn.Module, valid_error: float | None) -> None:
        entries = [entry for entry in self.keep if self._takes(entry, epoch, valid_error)]
        if valid_error is not None:
            self.best_valid_error = min(self.best_valid_error, valid_error)
        if entries:
            weights = {name: tensor.to("cpu", copy=True) for name, tensor in model.state_dict().items()}
            for entry in entries:
                self.weights[entry], self.kept_epochs[entry] = weights, epoch

    def restore(self, weights: dict[Keep, dict[str, Tensor]], kept_epochs: dict[Keep, int],
                best_valid_error: float) -> None:
        """A resumed run carries on from the saved best, so a later epoch must beat it to replace it."""
        self.weights, self.kept_epochs, self.best_valid_error = dict(weights), dict(kept_epochs), best_valid_error

    def load_first_into(self, model: nn.Module) -> None:
        first = self.keep[0]
        if first not in self.weights:
            raise RuntimeError(f"No epoch had a finite validation error, so there are no {first!r} weights to load.")
        model.load_state_dict(self.weights[first])

    def _takes(self, entry: Keep, epoch: int, valid_error: float | None) -> bool:
        if entry == "best_valid":
            return valid_error < self.best_valid_error
        if entry == "last":
            return epoch == self.epochs
        return entry == epoch
