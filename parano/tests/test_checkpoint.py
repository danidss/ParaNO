import json
import re
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

import parano.pretrained
from parano import PRETRAINED, Normalized, Normalizer, ParaNO, ParaNOConfig, from_pretrained, load, save
from parano.checkpoint import CONFIG_FILE, FORMAT, WEIGHTS_FILE
from parano.pretrained import REPOSITORY, SEEDS

FIXTURE = Path(__file__).parents[2] / "tests" / "fixtures" / "checkpoint"
GRID = (8, 8)


def tiny(**overrides):
    settings = dict(in_channels=2, out_channels=1, grid=GRID, width=4, depth=1, rank=1, linear_rank=1)
    return ParaNO(ParaNOConfig(**{**settings, **overrides}))


def channel_normalizer(channels):
    return Normalizer(torch.randn(channels), torch.rand(channels) + 0.5)


def point_normalizer(channels):
    return Normalizer(torch.randn(channels, *GRID), torch.rand(channels) + 0.5)


MODELS = {
    "hermitian": lambda: tiny(),
    "packed": lambda: tiny(inverse_fft="packed"),
    "grid_coordinates": lambda: Normalized(tiny(grid_coordinates=True), point_normalizer(2), channel_normalizer(1)),
    "time_queries": lambda: Normalized(tiny(time_steps=3, grid_coordinates=True), channel_normalizer(2)),
    "output_only": lambda: Normalized(tiny(inverse_fft="packed"), output=channel_normalizer(1)),
}


def inner(model):
    return model.model if isinstance(model, Normalized) else model


def config_of(model):
    return inner(model).config


def assert_same_function(loaded, model):
    assert type(loaded) is type(model) and config_of(loaded) == config_of(model)
    expected = model.state_dict()
    assert loaded.state_dict().keys() == expected.keys()
    assert all(torch.equal(tensor, expected[key]) for key, tensor in loaded.state_dict().items())
    x = torch.randn(2, 2, *GRID)
    with torch.no_grad():
        assert torch.equal(loaded(x), model(x))


@pytest.fixture
def saved(tmp_path):
    torch.manual_seed(0)
    model = MODELS["grid_coordinates"]().eval()
    return model, save(model, tmp_path / "saved")


def rewrite(path, change):
    if path.suffix == ".json":
        path.write_text(json.dumps(change(json.loads(path.read_text()))))
    else:
        save_file(change(load_file(path)), path)


def without(key):
    return lambda tensors: {name: tensor for name, tensor in tensors.items() if name != key}


def adding(key):
    return lambda tensors: {**tensors, key: torch.zeros(1)}


def without_setting(name):
    return lambda header: {**header, "config": {key: value for key, value in header["config"].items() if key != name}}


@pytest.mark.parametrize("kind", MODELS)
def test_a_saved_model_loads_as_the_same_function(kind, tmp_path):
    torch.manual_seed(0)
    model = MODELS[kind]().eval()
    assert_same_function(load(save(model, tmp_path / kind)), model)


@pytest.mark.parametrize("kind", ["hermitian", "time_queries"])
def test_the_files_hold_the_config_and_the_model_and_normalizer_weights_by_name(kind, tmp_path):
    torch.manual_seed(0)
    model = MODELS[kind]()
    folder = save(model, tmp_path / kind)
    normalizers = {name: getattr(model, name, None) for name in ("input", "output")}
    assert json.loads((folder / CONFIG_FILE).read_text()) == {
        "format": FORMAT, "config": config_of(model).to_dict(),
        "normalizers": {name: normalizer is not None for name, normalizer in normalizers.items()}}
    expected = {f"model.{key}" for key in inner(model).state_dict()}
    expected |= {f"{name}.{key}" for name, normalizer in normalizers.items() if normalizer is not None
                 for key in normalizer.state_dict()}
    assert set(load_file(folder / WEIGHTS_FILE)) == expected


@pytest.mark.parametrize("change, message", [
    (lambda header: {**header, "format": "parano/1"}, "not a parano/2 checkpoint"),
    (lambda header: {**header, "note": ""}, "fields must be exactly"),
    (lambda header: {**header, "normalizers": {**header["normalizers"], "target": False}}, "normalizers must be"),
    (lambda header: {**header, "config": {**header["config"], "padding": 0}}, "Unknown ParaNO settings"),
    (without_setting("inverse_fft"), re.escape("Missing ParaNO settings: ['inverse_fft']")),
])
def test_a_config_it_cannot_read_is_refused(saved, change, message):
    _, folder = saved
    rewrite(folder / CONFIG_FILE, change)
    with pytest.raises(ValueError, match=message):
        load(folder)


@pytest.mark.parametrize("change, key", [(without("model.lift.weight"), "model.lift.weight"),
                                         (without("output.std"), "output.std"), (adding("model.extra"), "model.extra")])
def test_a_missing_or_unknown_weight_is_refused_by_name(saved, change, key):
    _, folder = saved
    rewrite(folder / WEIGHTS_FILE, change)
    with pytest.raises((KeyError, RuntimeError), match=re.escape(key)):
        load(folder)


def test_the_committed_fixture_loads_and_saves_back_to_the_same_files(tmp_path):
    model = load(FIXTURE)
    folder = save(model, tmp_path / "again")
    assert json.loads((folder / CONFIG_FILE).read_text()) == json.loads((FIXTURE / CONFIG_FILE).read_text())
    stored, saved_again = load_file(FIXTURE / WEIGHTS_FILE), load_file(folder / WEIGHTS_FILE)
    assert stored.keys() == saved_again.keys()
    assert all(torch.equal(tensor, saved_again[key]) for key, tensor in stored.items())


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake Hugging Face serving a folder at a pinned revision, which records every file downloaded from it."""
    root, pinned, downloads = tmp_path / "hub", "0" * 40, []

    def download(repository, path, *, revision):
        assert (repository, revision) == (REPOSITORY, pinned)
        downloads.append(path)
        return str(root / path)

    monkeypatch.setattr(parano.pretrained, "REVISION", pinned)
    monkeypatch.setattr(parano.pretrained, "hf_hub_download", download)
    return root, downloads


def test_a_published_name_and_seed_download_only_the_model_files_and_load(hub):
    root, downloads = hub
    torch.manual_seed(0)
    model = MODELS["time_queries"]().eval()
    name, seed = PRETRAINED[0], SEEDS[-1]
    save(model, root / name / f"s{seed}")
    (root / name / f"s{seed}" / "record.json").write_text("{}")
    assert_same_function(from_pretrained(name, seed=seed), model)
    assert downloads == [f"{name}/s{seed}/{CONFIG_FILE}", f"{name}/s{seed}/{WEIGHTS_FILE}"]


@pytest.mark.parametrize("name, seed, message", [
    ("nl6/unknown", SEEDS[0], re.escape("the published ones are " + ", ".join(PRETRAINED))),
    (PRETRAINED[0], max(SEEDS) + 1, "published for the seeds"),
])
def test_an_unpublished_name_or_seed_is_refused_before_any_download(hub, name, seed, message):
    _, downloads = hub
    with pytest.raises(ValueError, match=message):
        from_pretrained(name, seed=seed)
    assert downloads == []


def test_the_published_weights_are_pinned_to_a_commit():
    assert re.fullmatch(r"[0-9a-f]{40}", parano.pretrained.REVISION)
