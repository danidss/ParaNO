"""A cell's model: its config from the cell's settings and the data's shape, and its published weights, which are
checked against the cell before they are used, so a cell always describes the weights scored for it."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch import nn

from parano import Normalized, ParaNO, ParaNOConfig, fraction_of_modes, from_pretrained, pretrained
from parano.checkpoint import CONFIG_FILE, FORMAT, NORMALIZERS
from paper import benchmarks, records
from paper.benchmarks.shape import DataShape
from paper.records import CheckpointRecord


def config_for(cell, shape: DataShape) -> ParaNOConfig:
    return ParaNOConfig(in_channels=shape.in_channels, out_channels=shape.out_channels, grid=shape.grid,
                        width=cell.width, modes=fraction_of_modes(shape.grid, cell.mode_fraction),
                        time_steps=shape.time_steps, grid_coordinates=cell.grid_coordinates,
                        inverse_fft=cell.inverse_fft)


def build(cell, shape: DataShape) -> ParaNO:
    return ParaNO(config_for(cell, shape))


@dataclass(frozen=True)
class Published:
    model: nn.Module
    record: CheckpointRecord


def load_published(cell, seed: int, *, device: str | torch.device = "cpu") -> Published:
    model = from_pretrained(cell.id, seed=seed, device=device)
    network = model.model if isinstance(model, Normalized) else model
    present = {side: isinstance(model, Normalized) and getattr(model, side) is not None for side in NORMALIZERS}
    return Published(model, checked_record(cell, seed, network.config, present))


def published_record(cell, seed: int) -> CheckpointRecord:
    """Without the weights: the config the published weights were stored with is read from their ``config.json``."""
    path = _download(f"{cell.id}/s{seed}/{CONFIG_FILE}")
    header = json.loads(path.read_text(encoding="utf-8"))
    if header.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} checkpoint.")
    return checked_record(cell, seed, ParaNOConfig.from_dict(header["config"]), header["normalizers"])


def checked_record(cell, seed: int, config: ParaNOConfig, normalizers: Mapping[str, bool]) -> CheckpointRecord:
    record = records.read(_download(f"{cell.id}/s{seed}/{records.RECORD_FILE}"))
    differences = config_differences(cell, config, normalizers) + record_differences(cell, seed, record)
    if differences:
        raise ValueError(f"The published {cell.id} s{seed} is not its cell: {'; '.join(differences)}.")
    return record


def config_differences(cell, found: ParaNOConfig, normalizers: Mapping[str, bool]) -> list[str]:
    """At the benchmark's own shape, so weights for another grid or channel count are refused too. ``normalizers``
    says which sides the weights carry a normaliser on."""
    expected = config_for(cell, benchmarks.shape(cell.benchmark, cell.task))
    differences = [f"{field.name} is {getattr(found, field.name)!r}, the cell's {getattr(expected, field.name)!r}"
                   for field in dataclasses.fields(ParaNOConfig)
                   if getattr(found, field.name) != getattr(expected, field.name)]
    for side in NORMALIZERS:
        present = normalizers[side]
        if present != (getattr(cell.normalizers, side) is not None):
            differences.append(f"it {'has' if present else 'lacks'} an {side} normaliser")
    return differences


def record_differences(cell, seed: int, record: CheckpointRecord) -> list[str]:
    """Tab. A1 prints the tuned learning rates to two digits, so a rate matches the cell when it rounds to it."""
    differences = [f"its record is for {name} {found!r}" for name, found, expected in
                   (("cell", record.cell, cell.id), ("seed", record.seed, seed),
                    ("selection", record.selection, cell.selection)) if found != expected]
    for field in dataclasses.fields(record.recipe):
        found, expected = getattr(record.recipe, field.name), getattr(cell.recipe, field.name)
        same = printed_equal(expected, found) if field.name == "lr" else found == expected
        if not same:
            differences.append(f"its recipe's {field.name} is {found!r}, the cell's {expected!r}")
    return differences


def printed_equal(printed: float, value: float) -> bool:
    """``printed`` is read as the decimal it prints as, which gives the digits it was printed to."""
    decimals = -Decimal(repr(printed)).as_tuple().exponent
    return round(value, decimals) == printed


def _download(path: str) -> Path:
    """At the weights' revision, so a record is always the one published with its weights."""
    return Path(hf_hub_download(pretrained.REPOSITORY, path, revision=pretrained.REVISION))
