"""The random streams the published runs drew, kept so that a seed trains the same weights: the global generators,
seeded once; a shuffling generator of the training batches' own; the calibration batch, drawn from one extra shuffled
pass before epoch 1; and time-query orders, which the protocol draws from the global generator."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def shuffled_batches(train: Dataset, batch_size: int, seed: int) -> DataLoader:
    """The runs' own DataLoader rather than a replay of it, so the batch orders are those it drew."""
    return DataLoader(train, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))


def calibration_batch(batches: DataLoader) -> Tensor:
    """Drawing it starts a pass of its own, so epoch 1 trains on the permutation after it."""
    return next(iter(batches))[0]


def capture_random_states(shuffling: torch.Generator) -> dict:
    """In tensors and plain types only, so a state file loads with ``weights_only=True``, which refuses NumPy's
    array."""
    _, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": {"keys": torch.from_numpy(keys.astype(np.int64)), "position": position, "has_gauss": has_gauss,
                      "cached_gaussian": cached_gaussian},
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(), "shuffling": shuffling.get_state()}


def restore_random_states(states: dict, shuffling: torch.Generator) -> None:
    """The shuffling generator is restored too: a fresh one would replay the first epoch's batch order. CUDA states go
    only to devices this host has, since a resumed job may see fewer."""
    random.setstate(states["python"])
    numpy = states["numpy"]
    np.random.set_state(("MT19937", numpy["keys"].numpy().astype(np.uint32), numpy["position"], numpy["has_gauss"],
                         numpy["cached_gaussian"]))
    torch.set_rng_state(states["torch"])
    torch.cuda.set_rng_state_all(states["cuda"][:torch.cuda.device_count()])
    shuffling.set_state(states["shuffling"])
