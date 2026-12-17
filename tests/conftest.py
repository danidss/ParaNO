from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import huggingface_hub
import numpy as np
import pytest

import nl6.data
import nl6.hub
import parano
import parano.pretrained
from parano import ParaNO, ParaNOConfig, Recipe, count_parameters

FIXTURES = Path(__file__).parent / "fixtures"
HUB = FIXTURES / "hub"
PINNED = "0" * 40
TINY = {"depth": 1, "rank": 2, "linear_rank": 2}
TINY_WIDTH = 4
TINY_EPOCHS = 2


@dataclass(frozen=True)
class TinySizes:
    width: int
    epochs: int


@pytest.fixture
def hub() -> Path:
    """tests/fixtures/hub, laid out as the Hugging Face repositories it stands in for."""
    return HUB


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """Serves tests/fixtures/hub as Hugging Face at a pinned revision, so the examples run their own download calls
    without the network. Returns the files downloaded, in order."""
    downloads = []

    def hf_hub_download(repo_id, filename, *, repo_type=None, revision=None, local_dir=None, **_):
        assert revision == PINNED, f"{repo_id}/{filename} was downloaded at an unpinned revision"
        downloads.append(f"{repo_id}/{filename}")
        target = Path(local_dir or tmp_path / "hub-cache" / repo_id) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(HUB / repo_id / filename, target)
        return str(target)

    for module in (huggingface_hub, nl6.hub, parano.pretrained):
        monkeypatch.setattr(module, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(nl6.hub, "REVISION", PINNED)
    monkeypatch.setattr(parano.pretrained, "REVISION", PINNED)
    dataset = HUB / nl6.data.REPOSITORY
    for path in dataset.rglob("*.h5"):
        monkeypatch.setitem(nl6.data.FILES, path.relative_to(dataset).as_posix(),
                            (nl6.hub.sha256(path), path.stat().st_size))
    monkeypatch.setenv("NL6_DATA", str(tmp_path / "nl6"))
    return downloads


@pytest.fixture
def dataset_folder(tmp_path, monkeypatch):
    """A folder holding a dataset's files as its Hugging Face repository lays them out, made the working directory,
    as after a download."""

    def copy(repository: str) -> Path:
        folder = shutil.copytree(HUB / repository, tmp_path / "data", dirs_exist_ok=True)
        monkeypatch.chdir(folder)
        return folder

    return copy


@pytest.fixture
def tiny_examples(monkeypatch) -> TinySizes:
    """The examples' configs and recipes at test sizes, whatever width, budget or epochs they ask for."""

    class TinyConfig:
        def __new__(cls, **fields):
            return ParaNOConfig(**{**fields, **TINY, "width": TINY_WIDTH})

        @staticmethod
        def for_budget(parameters, **fields):
            """The real search, on the budget the tiny width spends."""
            budget = count_parameters(ParaNO(TinyConfig(**fields)))
            return ParaNOConfig.for_budget(budget, **fields, **TINY)

    monkeypatch.setattr(parano, "ParaNOConfig", TinyConfig)
    monkeypatch.setattr(parano, "Recipe", lambda **fields: Recipe(**{**fields, "epochs": TINY_EPOCHS}))
    return TinySizes(TINY_WIDTH, TINY_EPOCHS)


@pytest.fixture
def own_arrays(tmp_path, monkeypatch):
    """train.npz, valid.npz and test.npz in the working directory, as the examples of one's own data read them."""
    rng = np.random.default_rng(0)
    for split, count in {"train": 6, "valid": 3, "test": 3}.items():
        np.savez(tmp_path / f"{split}.npz", inputs=rng.standard_normal((count, 2, 8, 8), dtype=np.float32),
                 targets=rng.standard_normal((count, 1, 8, 8), dtype=np.float32))
    monkeypatch.chdir(tmp_path)
    return tmp_path
