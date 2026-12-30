# Fixed-transport benchmark for the rearrangement

This folder runs the Gaussian-preserving rearrangement of this repository on
the benchmark of the `research/` folder of the Overleaf project
(`research/Experiments.pdf`, `research/python/`). The transport is an exact,
closed-form map, so nothing is fitted before the rearrangement and the
minimum volume is known. Any excess volume is due to the rearrangement alone.

## Contents

| File | Role |
|---|---|
| `laws.py` | The six fixed transports as `BaseTransportPredictor` objects (`FixedTransport`). |
| `references.py` | Volume of the transported ball and minimum volume, in closed form or by quadrature. |
| `reference_values.csv` | The same two volumes for the laws without a closed form here (`bend`, `periodic`). |
| `reference_methods.csv` | Results of the `research/` methods at 95%: its two flows and its shell maps. |
| `build_reference.py` | Rebuilds the two tables from the `research/results/` files. |
| `evaluate.py` | Two independent estimators of the volume of `T(S(B))`, and the Gaussian mass of `S(B)`. |
| `run.py` | Trains `RearrangedTransportPredictor` on a law and appends one row per coverage level. |
| `report.py` | Prints the rows next to the `research/` methods. |
| `test_benchmark.py` | Unit tests of the laws, the references, the estimators and one short training run. |
| `results/` | Output of the runs described below. |

## The laws

All are maps from `N(0, I_d)`; `d` is free (even for the last two).

| Name | Transport | Modes |
|---|---|---|
| `gaussian` | identity (null control: the ball is optimal) | 1 |
| `lognormal` | `exp(a z_j)` on each coordinate, `a = sqrt(2/d)` | 1 |
| `bend` | pairs `(x, t) -> (x, exp(b tanh x) t + 0.6 (x^2 - 1))`, `b = 0.9 / sqrt(d // 2)` | 1 |
| `linear` | same pairs with scale `exp(0.7 x)` | 1 |
| `mixture` | first coordinate sent to `0.25 N(-2.5, 1) + 0.75 N(2.5, 1)` | 2 |
| `periodic` | same pairs with scale `exp(cos(2.5 x))` | `2^(d/2)` |

The implementations agree with `research/python/targets.py` to `1e-10`, and
the reference volumes with its tables to eight digits (see the tests).

## What is measured

For a coverage level `m` (0.95 by default) and the ball `B` of Gaussian mass `m`:

- `ball / min`: volume of `T(B)` over the minimum volume. This is what is available.
- `ours / min`: volume of `T(S(B))` over the minimum volume. One is optimal.
- `recovered %`: `100 (Vol T(B) - Vol T(S(B))) / (Vol T(B) - min)`. Zero is the
  ball, 100 the optimum, negative is worse than the ball.
- `mass %`: Gaussian mass of `S(B)`, measured with the inverse flow on fresh
  Gaussian points. It must equal the nominal level; a gap means the ODE solve
  is not accurate enough and the volume is not comparable.

The volume ratio is estimated twice, from the forward map on uniform points of
the ball and from the inverse map on Gaussian points (the estimator of the
`research/` benchmark). The CSV keeps both, with standard errors and effective
sample sizes. The first has the smaller variance and is the one reported.

## Running

```bash
export PYTHONPATH=src

# tests, about one minute on one core
python -m unittest discover -s research_benchmark -v

# one law, one dimension, default settings
python research_benchmark/run.py --laws bend --dims 2

# the grid of the research/ benchmark, five seeds
python research_benchmark/run.py --dims 2 4 8 16 32 64 --seeds 0 1 2 3 4

# training levels: 95% only, or a band, instead of all levels
python research_benchmark/run.py --laws mixture --dims 2 --mass-range 0.95 0.95 --tag only95
python research_benchmark/run.py --laws mixture --dims 2 --mass-range 0.93 0.97 --tag band

# table next to the research/ methods
python research_benchmark/report.py --write
```

A default run in dimension two takes about four minutes of training and two of
evaluation on one core. Runs append to `results/rearrangement.csv`; use
`--tag` to tell settings apart and `--out` for a separate file.

## Settings

The defaults are those of
`notebooks/sandbox/study_exponential_gaussian_convolution.ipynb`: a network
with two hidden layers of 32 units and `tanh`, 12 epochs of 20 steps with
2,048 latent points each, learning rate `5e-3`, 20 RK4 steps in training and
80 in evaluation, and coverage levels drawn uniformly on `(0, 1)`. The vector
field is the sparse band (`--field sparse`); in dimension two it coincides with
the dense one. Everything runs in `float64`.

The flow of the `research/` benchmark differs: 12 bounded `tanh` features in
one hidden layer, a hard cap on the field, 40 Adam steps with 128 points per
level at the levels 0.5, 0.8 and 0.95, and 4 RK4 steps in training.

## First results

One seed, dimensions 2, 4 and 8, run on 29 December 2026 with all-level
training unless stated. `results/rearrangement.csv` has every row and
`results/summary.md` the full table. Entries are the share of the attainable
gain recovered at 95%, in percent, for dimensions 2 / 4 / 8.

| Law | Ours | Their flow, fixed | 80 shells | 320 shells |
|---|---:|---:|---:|---:|
| `lognormal` | 99.1 / 99.6 / 98.2 | 98.0 / n/a / n/a | 92.7 / n/a / n/a | n/a |
| `linear` | 97.6 / 98.5 / 97.3 | 98.2 / 84.6 / 68.5 | 88.1 / 83.1 / 80.5 | 98.9 / 96.7 / 96.8 |
| `bend` | 91.3 / 92.8 / 91.6 | 93.2 / 79.7 / 80.2 | 80.0 / 72.9 / 77.3 | n/a |
| `mixture` | -37.2 / -3.8 / 22.7 | -18.4 / -27.1 / -29.7 | 90.7 / 89.3 / 86.7 | n/a |
| `periodic` | -183.9 / -37.0 / -4.3 | -18.3 / -4.4 / -20.9 | 90.1 / 81.7 / 87.8 | 95.1 / 93.9 / 96.8 |

The Monte Carlo standard error of our entries is 0.4 to 2.4 points on the
unimodal laws and 2 to 4 points on the multimodal ones; it is not a spread
over seeds. Dimension 4 used `--batch-size 256` and dimension 8
`--batch-size 128`, which keeps the number of training points per epoch. On
`gaussian` the trained flow stays at the optimum (volume ratio 1.0000).

Other training levels, same settings otherwise:

| Law | d | Training levels | Ours |
|---|---:|---|---:|
| `mixture` | 2 | 0.93 to 0.97 | -0.8 ± 1.7 |
| `mixture` | 2 | 0.95 only | 1.0 ± 2.0 |
| `mixture` | 2 | 0.95 only, 36 epochs, 64 units | 5.4 ± 6.1 |
| `mixture` | 4 | 0.95 only | 0.8 ± 3.2 |
| `periodic` | 2 | 0.93 to 0.97 | 34.6 ± 2.5 |
| `periodic` | 2 | 0.95 only | 38.0 ± 3.9 |

- On the three unimodal laws the rearrangement recovers 91 to 99% of the
  attainable gain in every dimension tried. The small flow of the `research/`
  benchmark matches it in dimension 2 and falls behind in dimensions 4 and 8;
  the 80-shell map is below it throughout, and the 320-shell map is level with
  it on `linear`.
- On the two multimodal laws it does not work with these settings. With
  all-level training at best 23% is recovered, against 82 to 91% for the
  80-shell map, and in dimension 2 it is worse than the ball. On `mixture` in dimension 2
  that same map recovers 79.5% at 50% coverage and 0.4% at 80%, so the uniform
  average over levels is spent on the inner regions.
- Trained at or around 95%, it stays at the ball on `mixture` and recovers
  about a third of the gain on `periodic` in dimension 2. There the inverse
  estimator gives a lower figure (about 17 to 22%) than the forward one, a gap
  of 2 to 3 standard errors that points to ODE error; read the entry as 20 to
  40%. In dimensions 4 and 8 the two estimators agree within one standard
  error on every row.

## Limits

- One seed per setting, dimensions 2, 4 and 8 only, and no tuning beyond one
  longer and wider run.
- Memory of a training step grows like `points x hidden units x d x RK4 steps`.
  With the default 2,048 points per step, a run in dimension 8 was killed for
  lack of memory in an 8 GB workspace.
  Lower `--batch-size` in proportion (256 in dimension 4, 128 in dimension 8):
  with `--conditions` unchanged, an epoch sees the same number of points in
  more steps. Those two settings need under 2 GB and train in about 6 and 11
  minutes on one core.

- Volumes in high dimension are dominated by rare points. `ess_forward` in the
  CSV is the effective sample size of the reported estimate; on the two stress
  laws it collapses above dimension 16 with uniform sampling of the ball, and
  a tilted proposal is needed there (not implemented).
- `bend` and `periodic` have reference volumes only at 95% and only in the
  dimensions of the `research/` tables (2, 4, 8, 16, 32, 64).
- The ball volume of `bend` is a Monte Carlo value with relative error
  `1.6e-4`, which is 0.2% of the attainable gain.
