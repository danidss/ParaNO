# parano

ParaNO, the neural operator of *Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs*
([arXiv:2612.19029](https://arxiv.org/abs/2612.19029), [project page](https://circle-group.github.io/research/ParaNO),
[code](https://github.com/danidss/ParaNO)). Each ParaLayer adds a linear branch and a paradifferential branch, each
capturing different types of interactions. The paradifferential branch provides an inductive bias structured around
Bony's decomposition, from paradifferential calculus.

## Install

```bash
pip install parano
```

Python 3.10 or later, with PyTorch 2.4 or later.

## Score a published model

The paper's 13 models are published in [`danidss/ParaNO`](https://huggingface.co/danidss/ParaNO), each for the seeds
42, 1 and 2, under the names `parano.PRETRAINED` lists. This one is Tab. 3's SQG model, scored on TheNL6's test split
(`pip install nl6`):

```python
import nl6
from parano import TrajectoryDataset, evaluate, from_pretrained

model = from_pretrained("nl6/sqg")  # Tab. 3's SQG model, seed 42, with its normalisers; device="cuda" for a GPU
test = nl6.load("sqg").arrays("test")  # downloads the test split alone: trajectories (200, 20, 1, 64, 64)
rollouts = TrajectoryDataset(test["trajectories"], input_steps=10, output_steps=10)
print(evaluate(model, rollouts))  # mean relative L2 error of the 10-frame autoregressive rollouts
```

## Train on your own data

```python
import numpy as np

from parano import Normalized, OperatorDataset, ParaNO, ParaNOConfig, Recipe, evaluate, fit, save


def split(name):
    arrays = np.load(f"{name}.npz")  # inputs (N, C_in, H, W) and targets (N, C_out, H, W)
    return OperatorDataset(arrays["inputs"], arrays["targets"])


train, valid, test = split("train"), split("valid"), split("test")
config = ParaNOConfig.for_budget(2_000_000, in_channels=train.inputs.shape[1], out_channels=train.targets.shape[1],
                                 grid=train.inputs.shape[2:])  # the widest model within 2M parameters
model = Normalized.from_training_data(ParaNO(config), train)  # trains in normalised units, scores in physical ones
record = fit(model, train, valid=valid, recipe=Recipe(epochs=500, batch_size=8))
print(f"epoch {record.kept_epochs['best_valid']} kept, test error {evaluate(model, test):.4e}")
save(model, "my-parano")  # config.json and model.safetensors; parano.load("my-parano") reads them back
```

- **Selection.** `fit` takes no test split. It returns with the weights of the epoch with the lowest validation error
  loaded, or of the last epoch without `valid`. `keep=` chooses from `"best_valid"`, `"last"` and epoch numbers: the
  first is loaded, every one is in `record.weights`, and `record.kept_epochs` gives their epochs.
- **Resume.** `save_state_to=path` rewrites one training state every `save_state_every` epochs (one by default), and
  `fit(..., resume_from=path)` continues it.
- **Seed.** `fit(seed=)`, the default 0 included, reseeds every global generator and fixes the batch order, but not the
  initial weights, which the model drew when it was built: call `torch.manual_seed` before building it to repeat a run.

**Data.** Every dataset carries the protocol its samples are trained and scored with:

- `OperatorDataset(inputs, targets)` maps fields `(N, C, *S)` on any number of axes, one model call per sample. For
  fields stored as `(N, *S)`, add the channel axis: `x[:, None]`; otherwise the first grid axis is read as channels.
- `TrajectoryDataset(trajectories, *, input_steps, output_steps, static=None)` takes one window of
  `input_steps + output_steps` frames per trajectory, `(N, T, C, *S)`. It trains with teacher forcing and is scored on
  autoregressive rollouts, the input frames stacked along channels and followed by any time-independent `static`
  fields.
- `TimeQueryDataset(inputs, targets, steps=T)` trains a model with `time_steps=T`, called as `model(x, t)`; its
  targets stack the `T` queries along channels. Use it with `Recipe(calibrate=False)`.

**Normalisation.** `Normalized.from_training_data(model, train)` trains in units normalised by the training split's
channel statistics while losses and errors stay physical. `Normalizer(mean, std)` takes statistics of your own, per
channel or per point of a grid.

## A loop of your own

The recipe builds the optimiser and its schedule, and the dataset's protocol yields what each optimiser step trains on:

```python
import numpy as np
from torch.utils.data import DataLoader

from parano import OperatorDataset, ParaNO, ParaNOConfig, Recipe, evaluate, relative_l2


def split(name):
    arrays = np.load(f"{name}.npz")  # inputs (N, C_in, H, W) and targets (N, C_out, H, W)
    return OperatorDataset(arrays["inputs"], arrays["targets"])


train, test = split("train"), split("test")
model = ParaNO(ParaNOConfig(in_channels=train.inputs.shape[1], out_channels=train.targets.shape[1],
                            grid=train.inputs.shape[2:], width=64))
recipe = Recipe(epochs=500, batch_size=8)
loader = DataLoader(train, batch_size=recipe.batch_size, shuffle=True)
model.calibrate(next(iter(loader))[0])  # branch calibration on one batch, as fit does with Recipe.calibrate
optimizer, scheduler = recipe.optimizer(model.parameters(), steps_per_epoch=len(loader))
for epoch in range(recipe.epochs):
    for inputs, targets in loader:
        for model_inputs, step_targets in train.protocol.training_steps(inputs, targets):
            relative_l2(model(*model_inputs), step_targets).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
        scheduler.step()  # OneCycle steps once per batch
print(evaluate(model, test))
```

## Settings

| `ParaNOConfig` | Default | Meaning |
|---|---|---|
| `in_channels`, `out_channels` | | Channels of the input and output fields, grid coordinates not counted |
| `grid` | | The training grid, which fixes the number of Littlewood–Paley bands |
| `width` | | Hidden channels: set by hand, or the widest within a parameter budget with `ParaNOConfig.for_budget` |
| `depth` | 7 | ParaLayers |
| `rank`, `linear_rank` | 8, 8 | CP rank of the paradifferential and linear kernels |
| `modes` | every mode | Fourier modes per axis of the paradifferential kernels: centred on 0, and from 0 on the halved last axis |
| `linear_modes` | half per axis | The same for the linear branch; `fraction_of_modes(grid, f)` gives a fraction `f` of each axis's modes |
| `time_steps` | `None` | Time queries, answered through a sinusoidal time embedding |
| `grid_coordinates` | `False` | Append the `[0, 1]` coordinates of the incoming grid to the input, at any resolution |
| `inverse_fft` | `"hermitian"` | How the inverse real FFT reads the two self-conjugate columns of a spectrum: as their Hermitian parts, or `"packed"`, the reading the published HYP and shear-flow models were trained with |

| `Recipe` | Default | Meaning |
|---|---|---|
| `epochs`, `batch_size` | 500, 8 | |
| `lr`, `weight_decay` | 2e-3, 1e-5 | AdamW on the relative L2 loss, with a OneCycle schedule peaking at `lr` and stepping once per batch |
| `calibrate` | `True` | Set each layer's gates from one batch before training, so every layer starts at unit gain |
| `rollout_chunk` | `None` | Windows per backward pass, which bounds memory without changing what is trained |

`count_parameters(model)` counts real numbers, a complex weight twice, as the paper does.

## Checkpoints

`save(model, folder)` writes `config.json` and `model.safetensors` (format `parano/2`), with the normalisers of a
`Normalized` model. `load(folder)` restores it, and refuses a file with a missing or unknown setting or weight.
`from_pretrained(name, seed=42)` downloads one of the paper's models at a pinned revision and loads it.

## Citation

```bibtex
@article{sanchez2026paradifferential,
  title={Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs},
  author={Sanchez, Daniel and Birdal, Tolga and Zafeiriou, Stefanos and Foti, Simone and Esposito, Massimiliano},
  journal={arXiv preprint arXiv:2612.19029},
  year={2026}
}
```

## Licence

MIT, for the code and the published weights.
