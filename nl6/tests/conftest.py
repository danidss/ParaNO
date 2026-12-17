import dataclasses

import pytest

from nl6 import TASKS

ROLLOUT_20 = dict(dt=0.01, t_end=0.2, record_step=0.01)

SMALL = {
    "sqg": dict(resolution=16, store_resolution=8, init_peak=3.0, init_width=1.0, init_k_max=4.0, dt=0.01, spin_up=0.02,
                record_step=0.01, frames=20),
    "ks": dict(resolution=16, store_resolution=8, contour_points=16, dt=0.025, spin_up=0.05, record_step=0.05, frames=20, init_rms=0.1),
    "stf": dict(resolution=16, store_resolution=8, init_peak=3.0, init_k_max=4.0, **ROLLOUT_20),
    "vaw": dict(resolution=16, store_resolution=8, init_peak=3.0, init_k_min=1.0, init_k_max=5.0, medium_k_max=3.0, **ROLLOUT_20),
    "dno": dict(resolution=16, evaluation_resolution=32, store_resolution=8, hos_order=4, spin_order=2,
                peak_wavenumber=2.0, k_min=1.0, k_max=3.0, steps_per_period=8, spin_periods=0.5, ramp_periods=0.25,
                state_cutoff=4.0, accuracy_tolerance=1.0, tail_tolerance=1.0, defect_tolerance=1.0),
    "hyp": dict(resolution=16, store_resolution=8, init_peak=2.0, init_k_max=3.0),
}


@pytest.fixture(scope="session")
def tiny():
    return {name: dataclasses.replace(TASKS[name].params, **overrides) for name, overrides in SMALL.items()}


@pytest.fixture
def shrink(tiny, monkeypatch):
    """Registers a task on a tiny grid with a few samples per split, so that building and checking it takes a moment."""

    def shrink(name, *, n_train=4, n_valid=2, n_test=2):
        task = dataclasses.replace(TASKS[name], params=tiny[name], n_train=n_train, n_valid=n_valid, n_test=n_test)
        monkeypatch.setitem(TASKS, name, task)
        return task

    return shrink
