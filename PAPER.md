# The paper's numbers

Where each ParaNO number printed in the main text of *Paradifferential Neural Operators: Better Call Bony for
Non-Linear PDEs* ([arXiv:2612.19029v1](https://arxiv.org/abs/2612.19029v1)) comes from, and how to check it.
`python -m paper reproduce <target>` checks a target against the published weights, their records and the paper's
printed digits ([README](README.md#check-a-number-from-the-paper)); `python -m paper list <target>` shows its
settings.

## Map

| In the paper | Target | Code | Published weights | Weights kept | Split scored |
|---|---|---|---|---|---|
| Tab. 1, ParaNO's row | `tab1` | `paper/cells/geo_pde.py` | `geo_pde/{navier_stokes,darcy,plasticity,airfoil,pipe}` | last epoch | test |
| Tab. 2, ParaNO's row | `tab2` | `paper/cells/the_well.py` | `the_well/{rayleigh_benard,shear_flow}` | lowest validation error | test |
| Tab. 3, ParaNO's row | `tab3` | `paper/cells/nl6.py` | `nl6/{dno,hyp,ks,sqg,stf,vaw}` | lowest validation error | test |
| Fig. 1, ParaNO's point | `fig1` | `paper/cells/geo_pde.py` | `geo_pde/navier_stokes` | last epoch | test |
| Fig. 5, each column's sample | `fig5` | `paper/reported.toml` | none: a listing | — | — |
| The headline numbers | `claims` | `paper/reproduce/claims.py` | those of Fig. 1, Tab. 2 and Tab. 3 | as their tables | test |

Each published name holds the seeds 42, 1 and 2, as `<name>/s<seed>/` in the Hugging Face model
[`danidss/ParaNO`](https://huggingface.co/danidss/ParaNO). A table cell is the mean over the seeds and, after ±, their
sample standard deviation. Fig. 1 places ParaNO at its real parameter count, complex weights counted twice
(`parano.count_parameters`), and at its Navier–Stokes error. `fig5` lists the sample each column of Fig. 5 shows.

| Headline number | Computed from ParaNO's recorded means and the baselines' printed values |
|---|---|
| 23% on Navier–Stokes | One minus the ratio of ParaNO's error to the strongest baseline's in Tab. 1, HO-FNO's |
| 13% and 22% on The Well | The same, on Rayleigh–Bénard and shear flow in Tab. 2 |
| Five of the six NL6 tasks | The tasks of Tab. 3 where ParaNO's error is below the strongest baseline's |
| 1.6× to 3.7×; 1.56× on STF and 3.7× on SQG, over HO-FNO | The strongest baseline's error over ParaNO's, smallest and largest over the tasks ParaNO wins |

Baseline values are taken as printed, Tab. 3's medians where it marks them with †. `paper/reported.toml` holds every
printed value the checks use; the verdicts are at the digits printed.

## Protocols

| Benchmark | Tasks | Validation split | Weights kept |
|---|---|---|---|
| Geo-PDE | Navier–Stokes, Darcy, Plasticity, Airfoil, Pipe | none | last epoch |
| The Well | Rayleigh–Bénard, shear flow | The Well's | lowest validation error |
| TheNL6 | each of the six | 200 samples | lowest validation error |

Tab. A5 gives the Geo-PDE and The Well train and test sizes; `python -m paper list` prints every split's size.

- **Kinds of task.** An operator task maps each input to its target in one model call. A rollout task takes 10 frames,
  stacked along channels, and predicts the next frame; it is trained with teacher forcing and scored on its 10-frame
  autoregressive rollout, one window per trajectory. Plasticity answers 20 time queries, one optimiser step per query.
- **Training.** 500 epochs of AdamW on the relative L2 loss with a OneCycle schedule, at the settings Tab. A1 prints
  for each cell (`python -m paper list <cell>`). The test split never selects weights.
- **Seeds.** 42, 1 and 2 for every cell.
- **Scoring.** Every error `reproduce` computes, and every published record, is scored in IEEE fp32.
- **Metric.** A sample's error is the relative L2 error `‖ŷ − y‖₂ / ‖y‖₂` over every frame, channel and grid point
  of its target, in float64. A cell's error is the mean over its test samples, printed ×1e-3 in Tab. 1–3.
  `parano.relative_errors` and `nl6.Benchmark.relative_errors` compute it, and agree to the bit on TheNL6 on the
  CPU.

## Data

| Benchmark | Source | Hosted as | Licence |
|---|---|---|---|
| Geo-PDE | Navier–Stokes and Darcy from FNO (Li et al., 2021); Plasticity, Airfoil and Pipe from Geo-FNO (Li et al., 2023) | [`danidss/GeoPDE-ParaNO`](https://huggingface.co/datasets/danidss/GeoPDE-ParaNO), the files unchanged | none stated by their authors; their code repositories are MIT |
| The Well | Rayleigh–Bénard and shear flow (Ohana et al., 2024) | [`danidss/TheWell-ParaNO`](https://huggingface.co/datasets/danidss/TheWell-ParaNO), one projected 20-frame window per trajectory | CC-BY-4.0 |
| TheNL6 | This paper | [`danidss/TheNL6`](https://huggingface.co/datasets/danidss/TheNL6) | CC-BY-4.0 |

`python -m paper data <benchmark>` downloads a benchmark at its pinned revision and checks every file against pinned
SHA-256 digests; `python -m paper data the_well --build` makes The Well's files again from The Well's own and checks
them against the same digests.

## Baselines

The baselines' rows are reported as the paper prints them. Their code:

| Baseline | Repository | Commit |
|---|---|---|
| Transolver | [thuml/Transolver](https://github.com/thuml/Transolver) | `75e0f67643806a81cd1d3f6adc88dd8c02416fe7` |
| LaMO | [M3RG-IITD/LaMO](https://github.com/M3RG-IITD/LaMO) | `c434a63eff71daea21d2c7da467c3558219d2555` |
| SAOT | [chenhong-zhou/SAOT](https://github.com/chenhong-zhou/SAOT) | `721e6d2080ce6a337cc84895c14d3044e3969353` |
| MSPT | [pedrocurvo/mspt](https://github.com/pedrocurvo/mspt) | `e96f2972d0f62dfe72e4f9ee4acf81d5f70eb28e` |
| HO-FNO, FNO(+) | [AlexColagrande/HO-FNO](https://github.com/AlexColagrande/HO-FNO) | `3fadeccf875e974e038338bea02c0d6761cb170a` |
| CATO | Our implementations | — |
