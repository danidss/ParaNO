from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .generators import dno, hyp, ks, sqg, stf, vaw


@dataclass(frozen=True)
class Task:
    name: str
    title: str
    kind: str
    grid: tuple[int, int]
    fields: tuple[str, ...]
    targets: tuple[str, ...]
    static: tuple[str, ...] = ()
    frames: int = 0
    input_steps: int = 10
    output_steps: int = 10
    n_train: int = 1000
    n_valid: int = 200
    n_test: int = 200
    constants: dict = field(default_factory=dict, repr=False)
    params: Any = field(default=None, repr=False)
    generate: Callable[..., dict] | None = field(default=None, repr=False)

    @property
    def in_channels(self) -> int:
        return len(self.fields) if self.kind == "operator" else self.input_steps * len(self.fields) + len(self.static)

    @property
    def out_channels(self) -> int:
        return len(self.targets)


TASKS = {task.name: task for task in (
    Task(name="dno", title="Dirichlet-Neumann operator", kind="operator", grid=(64, 64),
         fields=("eta", "psi"), targets=("flux",), constants={"target": "nonlinear"},
         params=dno.DirichletNeumannParams(), generate=dno.generate_dirichlet_neumann),
    Task(name="hyp", title="Hyperelasticity", kind="operator", grid=(128, 128),
         fields=("u_x", "u_y"), targets=("f_x", "f_y"),
         params=hyp.HyperelasticityParams(), generate=hyp.generate_hyperelasticity),
    Task(name="ks", title="Kuramoto-Sivashinsky", kind="rollout", grid=(64, 64),
         fields=("u",), targets=("u",), frames=20,
         params=ks.KuramotoSivashinskyParams(), generate=ks.generate_kuramoto_sivashinsky),
    Task(name="sqg", title="Surface quasi-geostrophic turbulence", kind="rollout", grid=(64, 64),
         fields=("theta",), targets=("theta",), frames=20, constants={"sign_convention": sqg.SIGN_CONVENTION},
         params=sqg.SQGParams(), generate=sqg.generate_sqg),
    Task(name="stf", title="Shear-thinning flow", kind="rollout", grid=(64, 64),
         fields=("u_x", "u_y"), targets=("u_x", "u_y"), frames=20,
         params=stf.ShearThinningFlowParams(), generate=stf.generate_shear_thinning_flow),
    Task(name="vaw", title="Viscoacoustic waves", kind="rollout", grid=(64, 64),
         fields=("p", "p_t"), targets=("p", "p_t"), static=("c", "log_q"), frames=20,
         constants={"reference_frequency": vaw.ViscoacousticParams().reference_frequency},
         params=vaw.ViscoacousticParams(), generate=vaw.generate_viscoacoustic),
)}


def task(name: str) -> Task:
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}; choose from {', '.join(sorted(TASKS))}.")
    return TASKS[name]
