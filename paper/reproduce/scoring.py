"""A seed's scores: its per-sample test errors, by position in the loaded test split, beside its record's errors at
the same positions, so a gap always compares the same samples."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import Dataset

from parano import count_parameters, load, relative_errors
from paper import records
from paper.models import load_published, published_record
from paper.records import RECORD_FILE, CheckpointRecord
from paper.train import checkpoint_folder


@dataclass(frozen=True)
class SeedScore:
    """``measured`` holds the errors of the first positions of the test split, or is None where no model ran."""

    cell: str
    seed: int
    record: CheckpointRecord
    measured: tuple[float, ...] | None
    parameters: int

    @property
    def full_split(self) -> bool:
        return self.measured is not None and len(self.measured) == len(self.record.test_errors)

    @property
    def recorded(self) -> tuple[float, ...]:
        """The record's errors at the positions measured."""
        return self.record.test_errors if self.measured is None else self.record.test_errors[: len(self.measured)]

    @property
    def gap(self) -> float | None:
        """Relative. A full split compares its mean, as the release gate does; the first samples compare each sample,
        since a few samples average little away."""
        if self.measured is None:
            return None
        if self.full_split:
            return abs(statistics.fmean(self.measured) - self.record.test_mean) / self.record.test_mean
        return max(abs(measured - recorded) / recorded for measured, recorded in zip(self.measured, self.recorded))


class FirstSamples(Dataset):
    """The first ``count`` samples of a dataset, sliced as it slices, so they are scored in the batches they would
    open a full scoring with."""

    def __init__(self, dataset: Dataset, count: int | None) -> None:
        self.dataset, self.protocol = dataset, dataset.protocol
        self.count = len(dataset) if count is None else min(count, len(dataset))

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: slice) -> tuple[Tensor, Tensor]:
        return self.dataset[slice(*index.indices(self.count))]


def score_seed(cell, seed: int, test: Dataset, *, samples: int | None = None, device: str | torch.device = "cpu",
               checkpoints: str | Path | None = None) -> SeedScore:
    """The published weights, checked against the cell, or with ``checkpoints`` the output folder of ``paper train``.
    Scored in the batches the record was scored in."""
    if checkpoints is None:
        published = load_published(cell, seed, device=device)
        model, record = published.model, published.record
    else:
        folder = checkpoint_folder(checkpoints, cell, seed)
        model, record = load(folder, device=device), records.read(folder / RECORD_FILE)
    return scored(cell, seed, model, record, test, samples=samples)


def scored(cell, seed: int, model: nn.Module, record: CheckpointRecord, test: Dataset, *,
           samples: int | None) -> SeedScore:
    if len(test) != len(record.test_errors):
        raise ValueError(f"The test split of {cell.id} holds {len(test)} samples; the record of s{seed} scores "
                         f"{len(record.test_errors)}.")
    errors = relative_errors(model, FirstSamples(test, samples), batch_size=record.recipe.batch_size)
    return SeedScore(cell.id, seed, record, tuple(errors.tolist()), count_parameters(model))


def recorded_seed(cell, seed: int) -> SeedScore:
    """No model runs: the record and the stored config are downloaded and checked against the cell."""
    record = published_record(cell, seed)
    return SeedScore(cell.id, seed, record, None, record.parameters)
