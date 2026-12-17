# nl6

TheNL6, the Non-Linear Six, is the benchmark of *Paradifferential Neural Operators: Better Call Bony for Non-Linear
PDEs* ([arXiv:2612.19029](https://arxiv.org/abs/2612.19029), [code](https://github.com/danidss/ParaNO)): six
non-linear PDE tasks on periodic grids, each isolating one class of algebraic non-linearity. This package loads the
published files, scores a model by the paper's protocol, and holds the generators and validation checks the files
were made and checked with. The [dataset card](https://huggingface.co/datasets/danidss/TheNL6) describes the data.

| id | Task | Kind | Input | Target | Grid |
|---|---|---|---|---|---|
| `dno` | Dirichlet–Neumann operator | operator | surface (η, ψ) | normal flux G(η)ψ − \|D\|ψ | 64 × 64 |
| `hyp` | Hyperelasticity | operator | displacement u | Div P(I + ∇u) | 128 × 128 |
| `ks` | Kuramoto–Sivashinsky | rollout | 10 frames of u | next 10 frames | 64 × 64 |
| `sqg` | Surface quasi-geostrophic turbulence | rollout | 10 frames of θ | next 10 frames | 64 × 64 |
| `stf` | Shear-thinning flow | rollout | 10 frames of u | next 10 frames | 64 × 64 |
| `vaw` | Viscoacoustic waves | rollout | 10 frames of (p, ∂ₜp), medium (c₀, log Q) | next 10 frames of (p, ∂ₜp) | 64 × 64 |

## Install

```bash
pip install nl6
```

Python 3.10 or later, with PyTorch 2.4 or later.

## Use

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

- `bench.arrays(split)` reads `<id>/<split>.h5` from `$NL6_DATA` (default `~/.cache/nl6`), with `split` one of
  `train`, `valid` and `test`. A missing file is downloaded from the Hugging Face dataset `danidss/TheNL6` at the
  revision `nl6.data.REVISION` pins, and a file whose size or SHA-256 differs from `nl6.data.FILES` is refused.
- `bench.relative_errors(model, split)` gives the per-sample errors behind `bench.score`, in the order of the split.
- `nl6.fetch(name, part)` downloads one file: a split, `checks/train_valid` or `checks/test`.

A split read with h5py alone:

```python
import h5py

with h5py.File("sqg/test.h5", "r") as file:  # from the Hugging Face dataset danidss/TheNL6
    print(dict(file.attrs))  # format, task, split, seeds and the generator's parameters
    index = file["index"][()]  # each sample's number in the recipe
    trajectories = file["trajectories"][()]  # float32, (200, 20, 1, 64, 64)
inputs, targets = trajectories[:, :10], trajectories[:, 10:]
```

## Protocol

- **Splits.** 1,400 samples per task. A seeded permutation (seed 42) of samples 0–1199 gives 1,000 train and 200
  valid samples; the 200 test samples are 1200–1399. Every file stores its samples' numbers.
- **Operator tasks:** one model call per sample.
- **Rollout tasks:** the input is the first 10 frames stacked along channels, followed by the medium's two channels
  for `vaw`. The model predicts one frame per call and is rolled out on its own predictions for 10 frames, with one
  window per trajectory.
- **Metric:** each test sample's relative L2 error over every channel, grid point and predicted frame, in float64,
  averaged over the test split. A training run is selected at the epoch with the lowest validation error.

## Recipe and checks

The files are the benchmark: float64 GPU solves of chaotic systems change with the hardware, the PyTorch and CUDA
versions and the batch size, so a new run of the recipe does not reproduce their bytes. The recipe (seed 0, samples
0–1399, each task's default parameters) and every validation check ship with the package:

```bash
python -m nl6 list                                  # the six tasks
python -m nl6 build dno --out data --device cuda    # data/dno/{train,valid,test}.h5
python -m nl6 check data/dno --device cuda          # every check on every sample, into data/dno/checks/
python -m nl6 verify ks --samples 64 --device cuda  # the checks on the first freshly generated samples, writing nothing
```

`check` and `verify` exit 1 when a check fails, and every command exits 2 when it cannot run as asked.

Sample *i* comes from its own random stream, keyed by the seed, *i* and its attempt, so its draws depend neither on
the batch nor on the device. The dataset card lists the checks C1–C6 and their thresholds.

## Citation

```bibtex
@article{sanchez2026paradifferential,
  title={Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs},
  author={Sanchez, Daniel and Birdal, Tolga and Zafeiriou, Stefanos and Foti, Simone and Esposito, Massimiliano},
  journal={arXiv preprint arXiv:2612.19029},
  year={2026}
}
```

## Licences

The code is MIT. TheNL6's files are CC-BY-4.0.
