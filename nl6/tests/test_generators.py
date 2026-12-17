import numpy as np
import pytest

from nl6 import TASKS, generate
from nl6.generators import SEED

SHAPES = {
    "sqg": {"trajectories": (3, 20, 1, 8, 8)},
    "ks": {"trajectories": (3, 20, 1, 8, 8)},
    "stf": {"trajectories": (3, 20, 2, 8, 8)},
    "vaw": {"trajectories": (3, 20, 2, 8, 8), "static": (3, 2, 8, 8)},
    "dno": {"inputs": (3, 2, 8, 8), "targets": (3, 1, 8, 8)},
    "hyp": {"inputs": (3, 2, 8, 8), "targets": (3, 2, 8, 8)},
}


def test_the_registry_holds_the_six_tasks():
    assert sorted(TASKS) == ["dno", "hyp", "ks", "sqg", "stf", "vaw"]


@pytest.mark.parametrize("name", sorted(TASKS))
def test_generators_are_deterministic_whatever_the_batch_size(name, tiny):
    task = TASKS[name]
    first = task.generate(3, seed=0, params=tiny[name], batch_size=2)
    again = task.generate(3, seed=0, params=tiny[name], batch_size=2)
    single = task.generate(3, seed=0, params=tiny[name], batch_size=3)
    other = task.generate(3, seed=1, params=tiny[name], batch_size=2)
    fields = {key: value for key, value in first.items() if key != "attempts"}
    assert {key: value.shape for key, value in fields.items()} == SHAPES[name]
    for key, value in fields.items():
        assert value.dtype == np.float32 and np.isfinite(value).all()
        np.testing.assert_array_equal(value, again[key])
        np.testing.assert_allclose(value, single[key], rtol=1e-5, atol=1e-6)
        assert not np.allclose(value, other[key])


def test_generate_keeps_the_recipes_samples_at_the_numbers_asked_for(shrink):
    task = shrink("hyp")
    recipe = task.generate(5, seed=SEED, params=task.params)
    arrays = generate("hyp", [4, 1])
    assert set(arrays) == set(recipe) | {"attempts"}
    for key, value in arrays.items():
        np.testing.assert_array_equal(value, np.asarray(recipe.get(key, np.ones(5, dtype=np.int32)))[[4, 1]])
