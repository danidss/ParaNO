# Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs

Daniel Sanchez, Tolga Birdal, Stefanos Zafeiriou, Simone Foti and Massimiliano Esposito

[arXiv:2612.19029](https://arxiv.org/abs/2612.19029) · [Project page](https://circle-group.github.io/research/ParaNO) ·
[Model](https://huggingface.co/danidss/ParaNO) · [TheNL6](https://huggingface.co/datasets/danidss/TheNL6)

ParaNO is a Fourier neural operator built on paradifferential calculus. In each ParaLayer, a paradifferential branch
splits two learned fields into Littlewood–Paley bands and routes every pair of bands through Bony's decomposition into
low–high, high–low and remainder interactions, each mixed by its own spectral kernel. A linear spectral branch runs
alongside, and learned gates combine the two. The paper also introduces TheNL6, six non-linear PDE tasks on periodic
grids, each isolating one class of algebraic non-linearity.

![The ParaNO architecture, Fig. 4 of the paper](assets/architecture.png)

| Path | Contents |
|---|---|
| [`parano/`](parano) | The model, its datasets and training, and the published weights (`pip install parano`) |
| [`nl6/`](nl6) | TheNL6: loading, the evaluation protocol, the generators and the validation checks (`pip install nl6`) |
| [`paper/`](paper) | The paper's cells and benchmarks, to train a cell or check the paper's numbers (in this repository only) |
| [`examples/`](examples) | The code of this README, which CI runs |
| [`PAPER.md`](PAPER.md) | Where each ParaNO number of the paper comes from |
| [`tests/`](tests) | Tests across the packages, the examples and the documents |

## Try ParaNO

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu  # optional, first: a CPU-only PyTorch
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

`parano.PRETRAINED` names the paper's 13 models, `"<benchmark>/<task>"`, each published for the seeds 42, 1 and 2
(`from_pretrained(name, seed=1)`). Each download is pinned to one revision of
[`danidss/ParaNO`](https://huggingface.co/danidss/ParaNO), whose [card](parano/MODEL_CARD.md) lists them.

## Use TheNL6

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

Any callable that maps a batch of inputs to outputs can be scored. Each split is also an HDF5 file of the Hugging Face
dataset [`danidss/TheNL6`](https://huggingface.co/datasets/danidss/TheNL6), which h5py reads alone:

```bash
hf download danidss/TheNL6 sqg/test.h5 --repo-type dataset --local-dir .
```

```python
import h5py

with h5py.File("sqg/test.h5", "r") as file:  # from the Hugging Face dataset danidss/TheNL6
    print(dict(file.attrs))  # format, task, split, seeds and the generator's parameters
    index = file["index"][()]  # each sample's number in the recipe
    trajectories = file["trajectories"][()]  # float32, (200, 20, 1, 64, 64)
inputs, targets = trajectories[:, :10], trajectories[:, 10:]
```

The [dataset card](nl6/DATASET_CARD.md) describes the tasks, the files and the validation checks.

## Train ParaNO on your data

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

- `fit` takes no test split. It returns with the weights of the epoch with the lowest validation error loaded, or of
  the last epoch without `valid`; `keep=` keeps others too, in `record.weights`.
- `fit(..., save_state_to=path)` saves the training state after every epoch, and `resume_from=path` continues it.
- Rollouts (`TrajectoryDataset`) and time-query models (`TimeQueryDataset`) train with the same calls;
  [`parano/README.md`](parano/README.md) covers them and every setting.

A loop of your own gets the optimiser and its schedule from the recipe, and what each optimiser step trains on from
the dataset's protocol (one call per batch here; a rollout's teacher-forced windows, or one step per time query):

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

## Cost and limits

- **Memory.** `fit` records each epoch's peak CUDA memory in `record.history[i].peak_memory`, so a one-epoch run on a
  few samples sizes a long one. `Recipe(rollout_chunk=k)` backpropagates a rollout's windows `k` at a time, which bounds
  memory without changing what is trained.
- **Grids.** A model runs on any grid with as many axes as its training grid.
- **Trajectories.** `TrajectoryDataset` takes one window per trajectory and refuses a longer trajectory, cut it into
  windows of `input_steps + output_steps` frames first.
- **Precision.** The published records hold IEEE fp32 scores. `evaluate` warns when fp32 matmuls run in a reduced
  precision or autocast is on; training in mixed precision is untested.
- **Dimensions.** parano takes any number of spatial axes; the paper evaluates two-dimensional problems only, but the model
  works with any dimension.

## Check a number from the paper

`paper` runs from a clone, in the environment `uv sync` builds from `uv.lock` (Python 3.12, Linux x86-64):

```bash
git clone https://github.com/danidss/ParaNO
cd ParaNO
uv sync  # CPU PyTorch; on a GPU host: uv sync --no-group cpu --group cu126
source .venv/bin/activate
python -m paper list                               # the items, cells and datasets
python -m paper reproduce tab3 --records           # the published records against the paper, running no model
python -m paper reproduce nl6/sqg --samples 8      # each seed's first 8 test samples against its record
python -m paper reproduce all                      # every item, from each published model's full test split
```

Elsewhere, `pip install -e parano -e nl6 scipy` in Python 3.11 or later gives what `paper` imports.

- **Targets** are the items `tab1`, `tab2`, `tab3`, `fig1`, `fig5` and `claims`, `all` of them, or a cell named
  `<benchmark>/<task>`. [`PAPER.md`](PAPER.md) maps each to what the paper prints.
- **Verdicts** compare the records' means with the digits arXiv:2612.19029v1 prints, which `paper/reported.toml`
  holds, and each seed's score with its `record.json`, so a device's last digits cannot flip a verdict on the paper.
  The command exits 1 on any value that differs, and 2 when it cannot run as asked.
- **Downloads** are listed with their sizes before anything is fetched. The weights come from one pinned revision, and
  every data file is checked against pinned SHA-256 digests. Geo-PDE and The Well go to `$PAPER_DATA` (default
  `~/.cache/paper`), TheNL6 to `$NL6_DATA` (default `~/.cache/nl6`).
- **Devices.** Scores are computed in IEEE fp32 on any device. Another device or build of PyTorch sums in another
  order, so a seed's score may differ from its record in the last digits, within the tolerance `reproduce` allows;
  `--strict` holds every seed to 1e-5 of its record, on CUDA with the locked PyTorch.

## Train a cell

```bash
python -m paper list nl6/sqg                          # the settings Tab. A1 prints for the cell
python -m paper train nl6/sqg --device cuda           # seeds 42, 1 and 2, into runs/nl6/sqg/s<seed>/
python -m paper reproduce nl6/sqg --checkpoints runs  # each seed's test score against its own record
```

`train` trains a cell with the settings Tab. A1 prints, and writes each seed as the published weights are laid out:
`config.json`, `model.safetensors` and `record.json`. It saves the training state after every epoch, and the same
command with `--resume` continues from it. `--wandb <project>` also follows each seed on wandb from launch, and a
resumed seed continues its wandb run; wandb is in the repository's `dev` group, which `uv sync` installs.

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

- **Code and weights:** MIT.
- **TheNL6:** CC-BY-4.0.
- **TheWell-ParaNO:** CC-BY-4.0, as The Well.
- **GeoPDE-ParaNO:** the FNO and Geo-FNO files, unchanged; their authors released them with no stated licence (see
  [its card](paper/benchmarks/GEO_PDE_CARD.md)).
