"""C1-C3 and C6 bound each sample re-solved in float64 from its keyed draws, at the stored resolution, and
``reproduction`` compares the stored bytes with that re-solve rounded to float32. A chaotic task can re-solve
differently even on the stack that made the files, and on any other PyTorch/CUDA stack; the checks then describe the
re-solve, not the file. Baselines are fitted on the training samples and scored on the test samples like a model."""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from .. import tasks
from ..generators import SEED, generate
from ..splits import permutation_split
from .dno import QuadraticDirichletNeumann, check_dno
from .hyp import LinearElasticity, acoustic_minimum, check_hyp, energy_derivative, fit_linear_elasticity
from .ks import check_ks, linear_growth_error
from .report import Report, Samples, Zero
from .rollout import Persistence, RolloutSpec, rollout_nulls, rollout_truth, twin_growth
from .sqg import check_sqg
from .stf import FIT_ITERATIONS, FIT_SAMPLES, FrozenViscosity, check_stf
from .vaw import check_vaw, homogeneous_mode_energy

__all__ = ["BATCH_SIZES", "CHECKS", "FIT_ITERATIONS", "FIT_SAMPLES", "FrozenViscosity", "LinearElasticity", "Persistence",
           "QuadraticDirichletNeumann", "Report", "RolloutSpec", "Samples", "Zero", "acoustic_minimum", "check_dno",
           "check_hyp", "check_ks", "check_sqg", "check_stf", "check_vaw", "energy_derivative", "fit_linear_elasticity",
           "homogeneous_mode_energy", "linear_growth_error", "rollout_nulls", "rollout_truth", "run_checks", "twin_growth",
           "verify"]


CHECKS = {"dno": check_dno, "hyp": check_hyp, "ks": check_ks, "sqg": check_sqg, "stf": check_stf, "vaw": check_vaw}

BATCH_SIZES = {"dno": 8, "hyp": 4, "ks": 32, "sqg": 32, "stf": 8, "vaw": 32}


def run_checks(samples: Samples, *, device=None, batch_size: int | None = None, indices: list[int] | None = None) -> Report:
    name = samples.task.name
    if name not in CHECKS:
        raise ValueError(f"Task {name!r} has no validation checks; they exist for {', '.join(sorted(CHECKS))}.")
    indices = list(range(samples.count)) if indices is None else indices
    return CHECKS[name](samples, device, batch_size or BATCH_SIZES[name], indices)


def verify(name: str, *, samples: int = 8, params=None, device=None, batch_size: int | None = None) -> dict:
    """``params`` lets the tests check the generators on small grids; the command line checks the published recipe."""
    task = tasks.task(name)
    task = task if params is None else dataclasses.replace(task, params=params)
    arrays = generate(task, range(samples), device=device)
    train, test = permutation_split(samples, samples * task.n_train // (task.n_train + task.n_valid))
    data = Samples(task, task.params, SEED, {key: torch.from_numpy(np.asarray(value)) for key, value in arrays.items()}, train, test)
    return run_checks(data, device=device, batch_size=batch_size).summary()
