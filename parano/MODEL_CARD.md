---
license: mit
tags:
- neural-operators
- partial-differential-equations
datasets:
- danidss/TheNL6
- danidss/TheWell-ParaNO
- danidss/GeoPDE-ParaNO
---

# ParaNO

The published models of *Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs*
([arXiv:2612.19029](https://arxiv.org/abs/2612.19029), [project page](https://circle-group.github.io/research/ParaNO),
[code](https://github.com/danidss/ParaNO)). Precisely, ParaNO on every benchmark of Tab. 1–3, each trained with seeds 42, 1
and 2. ParaNO is a Fourier-based neural operator grounded in paradifferential calculus, leveraging Bony's decomposition to
efficiently learn the cross-scale frequency interactions caused by non-linearities.

## Models

| Name | Paper | Task | Channels | Grid | Weights kept |
|---|---|---|---|---|---|
| `geo_pde/navier_stokes` | Tab. 1, Fig. 1 | Navier–Stokes: 10 vorticity frames, rolled out for 10 | 10 → 1 | 64 × 64 | last epoch |
| `geo_pde/darcy` | Tab. 1 | Darcy flow: permeability to pressure | 1 → 1 | 85 × 85 | last epoch |
| `geo_pde/plasticity` | Tab. 1 | Plasticity: die profile to 4 fields at each of 20 time queries | 1 → 4 | 101 × 31 | last epoch |
| `geo_pde/airfoil` | Tab. 1 | Airfoil: mesh coordinates to Mach number | 2 → 1 | 221 × 51 | last epoch |
| `geo_pde/pipe` | Tab. 1 | Pipe: mesh coordinates to horizontal velocity | 2 → 1 | 129 × 129 | last epoch |
| `the_well/rayleigh_benard` | Tab. 2 | Rayleigh–Bénard: 10 frames of 4 fields, rolled out for 10 | 40 → 4 | 128 × 32 | lowest validation error |
| `the_well/shear_flow` | Tab. 2 | Shear flow: 10 frames of 4 fields, rolled out for 10 | 40 → 4 | 64 × 128 | lowest validation error |
| `nl6/dno` | Tab. 3 | Dirichlet–Neumann operator: surface to normal flux | 2 → 1 | 64 × 64 | lowest validation error |
| `nl6/hyp` | Tab. 3 | Hyperelasticity: displacement to Div P(I + ∇u) | 2 → 2 | 128 × 128 | lowest validation error |
| `nl6/ks` | Tab. 3 | Kuramoto–Sivashinsky: 10 frames, rolled out for 10 | 10 → 1 | 64 × 64 | lowest validation error |
| `nl6/sqg` | Tab. 3 | Surface quasi-geostrophic turbulence: 10 frames, rolled out for 10 | 10 → 1 | 64 × 64 | lowest validation error |
| `nl6/stf` | Tab. 3 | Shear-thinning flow: 10 frames, rolled out for 10 | 20 → 2 | 64 × 64 | lowest validation error |
| `nl6/vaw` | Tab. 3 | Viscoacoustic waves: 10 frames and the medium, rolled out for 10 | 22 → 2 | 64 × 64 | lowest validation error |

A rollout model predicts one frame per call from the previous 10, stacked along channels (with the medium's two
channels for `nl6/vaw`), and runs on its own predictions. Each model carries the normalisers it was trained with, if
any, and counts about 2M real parameters (`python -m paper list <name>` in the code repository gives each count and the
settings from Tab. A1).

## Files

`<benchmark>/<task>/s<seed>/` holds, for each name and seed:

- `config.json`: the format (`parano/2`), every `ParaNOConfig` setting, and which normalisers the model has;
- `model.safetensors`: the weights and the normalisers' statistics;
- `record.json`: how the weights were selected and trained, and the test split's error for each sample, keyed by its
  position in the split, with their mean.

`nl6/hyp` and `the_well/shear_flow` compute the `packed` inverse FFT, the reading of the self-conjugate Fourier columns
they were trained with; the others compute `hermitian`, each stated in `config.json`.

## Use

```bash
pip install parano nl6
```

```python
import nl6
from parano import TrajectoryDataset, evaluate, from_pretrained

model = from_pretrained("nl6/sqg")  # Tab. 3's SQG model, seed 42, with its normalisers; device="cuda" for a GPU
test = nl6.load("sqg").arrays("test")  # downloads the test split alone: trajectories (200, 20, 1, 64, 64)
rollouts = TrajectoryDataset(test["trajectories"], input_steps=10, output_steps=10)
print(evaluate(model, rollouts))  # mean relative L2 error of the 10-frame autoregressive rollouts
```

`from_pretrained(name, seed=42)` loads any of them at the revision the installed parano pins. In a clone of the code
repository, `python -m paper reproduce <name>` scores every seed of a model against its `record.json` and the paper.

## Limits

- The records hold IEEE fp32 scores; reduced-precision matmuls and autocast change the errors.

## Licence and citation

MIT. Please cite the paper:

```bibtex
@article{sanchez2026paradifferential,
  title={Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs},
  author={Sanchez, Daniel and Birdal, Tolga and Zafeiriou, Stefanos and Foti, Simone and Esposito, Massimiliano},
  journal={arXiv preprint arXiv:2612.19029},
  year={2026}
}
```
