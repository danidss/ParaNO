from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .. import tasks

SEED = 0


def generate(task: tasks.Task | str, indices: Iterable[int], *, device=None) -> dict[str, np.ndarray]:
    """The recipe runs from sample 0 in its own batches, and keeps the samples asked for, in their order. Solves change
    with the batch, so the largest index, which sets the last batch, can change the samples just below it."""
    task = tasks.task(task) if isinstance(task, str) else task
    indices = list(indices)
    count = max(indices) + 1
    arrays = task.generate(count, seed=SEED, params=task.params, device=device)
    arrays.setdefault("attempts", np.ones(count, dtype=np.int32))
    return {key: np.asarray(value)[indices] for key, value in arrays.items()}
