from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from parano.config import ParaNOConfig
from parano.model import ParaNO
from parano.normalization import Normalized, Normalizer

FORMAT = "parano/2"
CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
NORMALIZERS = ("input", "output")
HEADER_FIELDS = ("format", "config", "normalizers")


def save(model: nn.Module, folder: str | Path) -> Path:
    """A bare model is stored as a Normalized one without normalisers, so every file has the same layout."""
    normalized = model if isinstance(model, Normalized) else Normalized(model)
    if not isinstance(normalized.model, ParaNO):
        raise TypeError(f"Expected a ParaNO or a Normalized ParaNO; got {type(model).__name__}.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {key: tensor.detach().cpu().contiguous() for key, tensor in normalized.state_dict().items()}
    save_file(tensors, folder / WEIGHTS_FILE)
    header = {"format": FORMAT, "config": normalized.model.config.to_dict(),
              "normalizers": {name: getattr(normalized, name) is not None for name in NORMALIZERS}}
    (folder / CONFIG_FILE).write_text(json.dumps(header, indent=2) + "\n")
    return folder


def load(folder: str | Path, *, device: str | torch.device = "cpu") -> nn.Module:
    """Strict, so a model never runs with a weight or a setting silently dropped. safetensors and JSON execute no
    code, so a downloaded checkpoint is as safe to load as ``weights_only`` makes a pickle."""
    folder = Path(folder)
    header = _read_header(folder / CONFIG_FILE)
    tensors = load_file(folder / WEIGHTS_FILE)
    present = header["normalizers"]
    normalized = Normalized(ParaNO(ParaNOConfig.from_dict(header["config"])),
                            *(_stored_normalizer(tensors, name) if present[name] else None for name in NORMALIZERS))
    normalized.load_state_dict(tensors)
    model = normalized if any(present.values()) else normalized.model
    return model.to(device).eval()


def _read_header(path: Path) -> dict[str, Any]:
    header = json.loads(path.read_text())
    if not isinstance(header, dict) or header.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} checkpoint.")
    _require_exactly(path, "fields", header, HEADER_FIELDS)
    _require_exactly(path, "normalizers", header["normalizers"], NORMALIZERS)
    return header


def _require_exactly(path: Path, what: str, fields: Any, expected: tuple[str, ...]) -> None:
    found = sorted(fields) if isinstance(fields, dict) else fields
    if found != sorted(expected):
        raise ValueError(f"{path}'s {what} must be exactly {sorted(expected)}; found {found!r}.")


def _stored_normalizer(tensors: dict[str, Tensor], name: str) -> Normalizer:
    """From the stored statistics themselves, since a per-point normaliser takes the shape of its grid."""
    return Normalizer(tensors[f"{name}.mean"], tensors[f"{name}.std"])
