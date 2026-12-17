from __future__ import annotations

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch import nn

from parano.checkpoint import CONFIG_FILE, WEIGHTS_FILE, load

REPOSITORY = "danidss/ParaNO"
REVISION = "d37d4d40504ea84e12712868e7ef5453d34caf75"
PRETRAINED = (
    "geo_pde/navier_stokes", "geo_pde/darcy", "geo_pde/plasticity", "geo_pde/airfoil", "geo_pde/pipe",
    "the_well/rayleigh_benard", "the_well/shear_flow",
    "nl6/dno", "nl6/hyp", "nl6/ks", "nl6/sqg", "nl6/stf", "nl6/vaw",
)
SEEDS = (42, 1, 2)


def from_pretrained(name: str, *, seed: int = 42, device: str | torch.device = "cpu") -> nn.Module:
    """``name`` is ``"<benchmark>/<task>"``. Downloads are pinned to one revision, so a name always gives the same
    weights."""
    if name not in PRETRAINED:
        raise ValueError(f"No published ParaNO is named {name!r}; the published ones are {', '.join(PRETRAINED)}.")
    if seed not in SEEDS:
        raise ValueError(f"{name} was published for the seeds {SEEDS}; got {seed!r}.")
    config, weights = (_download(f"{name}/s{seed}/{file}") for file in (CONFIG_FILE, WEIGHTS_FILE))
    return load(config.parent, device=device)  # the hub's cache keeps a revision's files in one folder


def _download(path: str) -> Path:
    return Path(hf_hub_download(REPOSITORY, path, revision=REVISION))
