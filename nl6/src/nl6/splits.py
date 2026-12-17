"""Train and valid keep the seed-42 permutation of samples 0-1199 that the paper trained and selected on; the test samples
come after them, so none of their random draws is shared with a sample a model saw."""

from __future__ import annotations

import torch

from .tasks import Task

SPLITS = ("train", "valid", "test")
SEED = 42


def permutation_split(count: int, n_first: int) -> tuple[list[int], list[int]]:
    order = torch.randperm(count, generator=torch.Generator().manual_seed(SEED)).tolist()
    return order[:n_first], order[n_first:]


def split_indices(task: Task) -> dict[str, list[int]]:
    published = task.n_train + task.n_valid
    train, valid = permutation_split(published, task.n_train)
    return {"train": train, "valid": valid, "test": list(range(published, published + task.n_test))}
