import dataclasses
import math

import pytest
import torch

from nl6 import TASKS, generate, verify
from nl6.checks import CHECKS, Samples, run_checks
from nl6.generators import SEED


def finite_summary(report):
    values = [entry["value"] for entry in report["checks"].values()]
    values += [entry["score"] for entry in report["nulls"].values()]
    return values and all(math.isfinite(value) for value in values)


@pytest.fixture(scope="module")
def reports(tiny):
    return {name: verify(name, samples=6, params=tiny[name], batch_size=4) for name in sorted(CHECKS)}


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_checks_report_finite_values_and_both_baselines(name, reports):
    report = reports[name]
    assert finite_summary(report)
    assert {"trivial", "mean_symbol"} <= set(report["nulls"])
    assert report["checks"]["reproduction"]["value"] < 1e-5


def test_a_redrawn_sample_is_checked_from_the_draw_it_kept(tiny):
    params = dataclasses.replace(tiny["hyp"], admissible_stretch=0.6)
    task = dataclasses.replace(TASKS["hyp"], params=params)
    arrays = {key: torch.from_numpy(value) for key, value in generate(task, range(8)).items()}
    assert arrays["attempts"].max() > 1
    report = run_checks(Samples(task, params, SEED, arrays, list(range(6)), [6, 7])).summary()
    assert report["checks"]["reproduction"]["value"] < 1e-5


def test_trivial_baselines_are_the_task_baselines(reports):
    assert reports["dno"]["nulls"]["trivial"]["score"] == pytest.approx(1.0)
    assert reports["hyp"]["nulls"]["trivial"]["score"] == pytest.approx(1.0)
    assert reports["sqg"]["checks"]["C5"]["value"] == pytest.approx(reports["sqg"]["nulls"]["trivial"]["median"])


def test_identities_hold_on_small_grids(reports):
    waves = reports["dno"]["checks"]
    assert waves["C6a"]["value"] < 1e-12 and waves["C6b"]["value"] < 1e-12 and waves["C6c"]["value"] > 0
    solid = reports["hyp"]["checks"]
    assert solid["C6a"]["value"] < 1e-12 and solid["C6b"]["value"] < 1e-6 and solid["C6c"]["value"] < 1e-12
    assert solid["C6e"]["value"] > 0
    flow = reports["stf"]["checks"]
    assert flow["C6a"]["value"] < 1e-10 and flow["C6c"]["value"] < 1e-10
    acoustic = reports["vaw"]["checks"]
    assert acoustic["C6a"]["value"] < 1e-6 and acoustic["C6b"]["value"] < 1e-6
    turbulence = reports["sqg"]["checks"]
    assert turbulence["C6a"]["value"] < 1e-12
    chaos = reports["ks"]["checks"]
    assert chaos["C6a"]["value"] < 1e-6 and chaos["C6c"]["value"] < 1e-12 and chaos["C6d"]["value"] < 1e-12


def test_a_viscosity_fitted_per_test_sample_beats_one_fitted_on_training(reports):
    nulls = reports["stf"]["nulls"]
    assert nulls["newtonian_per_sample"]["score"] <= 1.01 * nulls["mean_symbol"]["score"]
    assert 0.05 < nulls["mean_symbol"]["fitted_over_zero_shear"] < 2.0
