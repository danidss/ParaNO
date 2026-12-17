---
license: cc-by-4.0
pretty_name: TheNL6
tags:
- neural-operators
- partial-differential-equations
size_categories:
- 1K<n<10K
---

# TheNL6

TheNL6, the Non-Linear Six, is the benchmark introduced in *Paradifferential Neural Operators: Better Call Bony for
Non-Linear PDEs* ([arXiv:2612.19029](https://arxiv.org/abs/2612.19029)). Its six tasks span the classes of algebraic
non-linearity on periodic grids, isolating different kinds of non-linearities:

| id | Task | Class | Input | Target | Grid |
|---|---|---|---|---|---|
| `sqg` | Surface quasi-geostrophic turbulence | semi-linear evolution, bilinear transport | 10 frames of θ | next 10 frames | 64 × 64 |
| `ks` | Kuramoto–Sivashinsky | semi-linear evolution, quadratic gradient | 10 frames of u | next 10 frames | 64 × 64 |
| `stf` | Shear-thinning flow | quasi-linear, fractional power of the strain rate | 10 frames of u | next 10 frames | 64 × 64 |
| `hyp` | Hyperelasticity | quasi-linear, negative and non-integer powers | displacement u | Div P(I + ∇u) | 128 × 128 |
| `vaw` | Viscoacoustic waves | parameter to state, medium-dependent fractional order | 10 frames of (p, ∂ₜp), medium (c₀, log Q) | next 10 frames of (p, ∂ₜp) | 64 × 64 |
| `dno` | Dirichlet–Neumann operator | parameter to state, analytic and non-polynomial | surface (η, ψ) | normal flux G(η)ψ − \|D\|ψ | 64 × 64 |

Every task lives on a periodic square, `[0, 2π)²`, or `[0, 16π)²` for Kuramoto–Sivashinsky. Each is solved
pseudospectrally in float64 on a finer, dealiased grid and stored in float32 by band-limited spectral projection.

## Files

Each task is a folder `<id>/` holding `train.h5`, `valid.h5` and `test.h5`, 1,000, 200 and 200 samples, and the two
check reports in `checks/`. `MANIFEST.sha256` has one line per array of every file, `<SHA-256>  <file>:<dataset>` (for
example `sqg/test.h5:trajectories`). Each hash covers the array's bytes in C order, as stored, and neither its
attributes nor the HDF5 file around it, whose bytes depend on the library that wrote it.

Each split file has:

- attributes `format` (`nl6/2`), `task`, `split`, `seed` (the recipe's), `split_seed` (the permutation's), `params`
  (every generator parameter, as JSON) and `constants` (the physical constants the task depends on, as JSON);
- `index`, each sample's number in the recipe, and `attempts`, the draws it needed to pass its generation-time
  acceptance test;
- for `dno` and `hyp`: `inputs` and `targets`, float32 `(N, C, H, W)`, with 2 and 1 channels for `dno` and 2 and 2
  for `hyp`;
- for the rollouts: `trajectories`, float32 `(N, 20, C, H, W)` with 1 channel for `sqg` and `ks` and 2 for `stf` and
  `vaw`, and for `vaw` also `static`, float32 `(N, 2, H, W)`.

`checks/train_valid.h5` checks samples 0–1199 and scores the baselines on the valid samples; `checks/test.h5` checks
the test samples and scores the baselines on them, while its liveness median covers samples 0–1399. Both fit the
baselines on the train samples.

A split read with h5py alone, after `hf download danidss/TheNL6 sqg/test.h5 --repo-type dataset --local-dir .`:

```python
import h5py

with h5py.File("sqg/test.h5", "r") as file:  # from the Hugging Face dataset danidss/TheNL6
    print(dict(file.attrs))  # format, task, split, seeds and the generator's parameters
    index = file["index"][()]  # each sample's number in the recipe
    trajectories = file["trajectories"][()]  # float32, (200, 20, 1, 64, 64)
inputs, targets = trajectories[:, :10], trajectories[:, 10:]
```

With the `nl6` package (`pip install nl6`), each split downloads and is checked against its SHA-256 when it is read:

```python
import nl6

bench = nl6.load("sqg")  # a split downloads when it is first read
print({name: tuple(array.shape) for name, array in bench.arrays("valid").items()})  # trajectories (200, 20, 1, 64, 64)
inputs, targets = bench.pairs("valid")  # 10 frames stacked as channels (200, 10, 64, 64); targets (200, 10, 1, 64, 64)
print(bench.indices("test")[:3])  # each sample's number in the recipe; the test split holds 1200-1399


def persistence(window):
    return window[:, -1:]  # predicts the last input frame again


print(bench.score(persistence))  # 10-frame autoregressive rollouts, mean relative L2 error
```

## Protocol

- **Splits.** A seeded permutation (seed 42) of samples 0–1199 gives the 1,000 train and 200 valid samples; the 200
  test samples are 1200–1399.
- **Operator tasks** (`dno`, `hyp`): one model call per sample.
- **Rollout tasks:** the input is the first 10 frames stacked along channels, followed by the medium's two channels
  for `vaw`. The model predicts one frame per call and is rolled out on its own predictions for 10 frames, with one
  window per trajectory.
- **Metric:** each test sample's relative L2 error over every channel, grid point and predicted frame, in float64,
  averaged over the test split. A run is selected at the epoch with the lowest validation error.

## Provenance

The `nl6` package holds the recipe and every check. The recipe draws sample *i* from its own random stream, keyed by
the seed (0), *i* and its attempt. The files were generated with torch 2.12.0+cu130 on an NVIDIA L40S. Float64 GPU
solves of chaotic systems change with the hardware, the PyTorch and CUDA versions and the batch size, so a new run of
the recipe does not reproduce these bytes: the files are the benchmark, and `python -m nl6 check` checks any folder
built again.

## Validation checks

A task passes only if every thresholded check passes on every sample.

| check | what it measures | threshold |
|---|---|---|
| C1 refinement | each sample re-solved in float64 from its keyed draws, at the stored resolution, against the same sample with each truncation refined in turn: halved time step, doubled grid, a longer expansion, a higher order. Rollouts compare all 20 frames | ≤ 1e-4 (`dno`: ≤ 1e-6 on the doubled grid, and the generator's accuracy tolerance for the expansion order) |
| C2 closure | rollouts: the target advanced from frame 10 of that solve, projected onto the stored grid and lifted back to the solve grid, against the fine solve | ≤ 0.1 × the mean-symbol baseline's error |
| C3 truncation tail | operator tasks: the fine target's energy discarded by projection onto the stored grid | ≤ 1e-6 |
| C4 mean-symbol baseline | the fitted mean-symbol baseline's error on the scored samples against the numerical data floor | ≥ 10 × the data floor |
| C5 persistence | rollouts: the persistence error, median over the scored samples | ≥ 0.2 |
| C6 identities | per task: conservation laws, energy budgets, self-adjointness, limits and closed forms | per task |
| liveness | rollouts: energy at frame 20 over frame 1, median | ≥ 0.1 |
| headroom | energy above 2/3 of the stored Nyquist | reported |
| reproduction | the stored bytes against that re-solve rounded to float32. A chaotic task can re-solve differently even on the stack that made the files, and on any other PyTorch/CUDA stack; the checks then describe the re-solve, not the file | reported: 0 on every published sample but one KS test sample, at 1.5 |

Every task ships two reference predictors, scored like a model: the trivial one (persistence for rollouts, zero for
operator tasks), and the mean-symbol baseline, the task's operator with its state or medium dependence removed.

## Licence and citation

CC-BY-4.0. Please cite the paper:

```bibtex
@article{sanchez2026paradifferential,
  title={Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs},
  author={Sanchez, Daniel and Birdal, Tolga and Zafeiriou, Stefanos and Foti, Simone and Esposito, Massimiliano},
  journal={arXiv preprint arXiv:2612.19029},
  year={2026}
}
```
