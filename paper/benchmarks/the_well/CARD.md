---
license: cc-by-4.0
pretty_name: TheWell-ParaNO
tags:
- neural-operators
- partial-differential-equations
- the-well
---

# TheWell-ParaNO

The two benchmarks from The Well in Tab. 2 of *Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs*
([arXiv:2612.19029](https://arxiv.org/abs/2612.19029)): Rayleigh–Bénard convection and shear flow, as the paper's runs
trained and scored on them. They are projected and windowed from The Well's files, so their results are not those of
The Well's own benchmark.

## How they were made

From The Well's published files, `rayleigh_benard` from Hugging Face at revision
`10e143ebedae8a9b1c699b95d5b1eb8feaae09b5` and `shear_flow` v2.0 from the Flatiron Institute, with The Well's own
train, validation and test splits:

- **Windows.** Each 200-frame trajectory gives one window of 20 consecutive stored frames: the first 10 are the input
  and the next 10 the target. The window's start is drawn uniformly over the valid starts, seeded by the trajectory's
  identity alone (dataset, file and index), so the choice depends on nothing else.
- **Projection.** Every field is projected spectrally onto the paper's grid, never strided: 512 × 128 to 128 × 32 for
  Rayleigh–Bénard and 256 × 512 to 64 × 128 for shear flow. A periodic axis keeps the Fourier modes below the coarse
  grid's Nyquist frequency. Rayleigh–Bénard's wall-bounded axis is reflected evenly first, so it keeps its cosine
  series, and both walls remain grid points.
- **Channels.** Four per frame: buoyancy (Rayleigh–Bénard) or tracer (shear flow), pressure, and the two velocity
  components.

## Files

| File | Trajectories |
|---|---|
| `rayleigh_benard/train.h5` | 1,400 |
| `rayleigh_benard/valid.h5` | 175 |
| `rayleigh_benard/test.h5` | 175 |
| `shear_flow/train.h5` | 896 |
| `shear_flow/valid.h5` | 112 |
| `shear_flow/test.h5` | 112 |

Each file holds one row per trajectory, in the order of The Well's files:

- `trajectories`: float32, (n, 20, 4, X, Y);
- `parameters`: float64, (n, 2), the Rayleigh and Prandtl numbers, or the Reynolds and Schmidt numbers;
- `starts`: the window's first frame in its trajectory;
- `index`: the trajectory's index in its source file;
- `source`: the source file, `<split>/<name>.hdf5` in The Well's dataset;
- `sha256`: the SHA-256 of the stored float32 frames the window was projected from.

Its attributes give the format, dataset, split, fields, walled axes, grid, window and input frames.

The ParaNO repository pins every array of every file by its SHA-256. There, `python -m paper data the_well` downloads
and checks the files, and `python -m paper data the_well --build` makes them again from The Well's files and checks
them against the same pins.

## Reading a split with h5py

```python
import h5py

with h5py.File("rayleigh_benard/test.h5", "r") as file:
    windows = file["trajectories"][()]
inputs, targets = windows[:, :10], windows[:, 10:]
```

## Licence and credit

CC-BY-4.0, as The Well, whose authors made every simulation: Ruben Ohana, Michael McCabe, Lucas Meyer, Rudy Morel,
Fruzsina J. Agocs, Miguel Beneitez, Marsha Berger, Blakesley Burkhart, Stuart B. Dalziel, Drummond B. Fielding, et al.
The Well: a large-scale collection of diverse physics simulations for machine learning. Advances in Neural Information
Processing Systems, 37:44989–45037, 2024.

## Citation

```bibtex
@article{sanchez2026paradifferential,
  title={Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs},
  author={Sanchez, Daniel and Birdal, Tolga and Zafeiriou, Stefanos and Foti, Simone and Esposito, Massimiliano},
  journal={arXiv preprint arXiv:2612.19029},
  year={2026}
}
```
