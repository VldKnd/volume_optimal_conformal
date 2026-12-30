# Potential benchmark for the rearrangement

A rearrangement `S` of the Gaussian ball never evaluates the frozen transport
`T`. Its loss, the volume of `T(S(B))` and the minimum volume depend on `T`
only through the log Jacobian `ell = log |det DT|`, that is through

    H(z) = |z|^2 / 2 + ell(z).

A test case here is therefore one scalar function on the latent space, with no
decoder, no inverse and no sampling from a law. The reasons and the full list
are on pages 7 to 11 of
`icml_2027/Notes/vladimirs_numerical_checks/FlowBenchmark.pdf` in the Overleaf
project. This folder implements groups A, B and C of that list: the laws of
the `research/` benchmark, written as potentials. Groups D and E are not
implemented yet.

`research_benchmark/` is the earlier version, which carries a decoder for each
law. The six laws that it shares with this folder give the same numbers.

## Contents

| File | Role |
|---|---|
| `potentials.py` | The eleven potentials, their registry, the published cases (`SUITES`) and `PotentialTransport`, which shows a potential to the trainer as a transport with a log Jacobian only. |
| `reference_volumes.py` | Exact volume of the ball image and exact minimum volume, by quadrature. |
| `evaluate.py` | Two independent estimators of the volume of `S(B)` over the minimum, the Gaussian mass of `S(B)` and the mass that it leaves outside the optimal region. |
| `run.py` | Trains `RearrangedTransportPredictor` on a potential and appends one row per fit. |
| `report.py` | Prints the rows next to the flows and shell maps of `research/`. |
| `test_benchmark.py` | 20 unit tests. |
| `build_published.py` | Copies the values of `research/` used by the tests and the report. |
| `research_values.json`, `published_methods.csv` | Output of `build_published.py`. |
| `results/` | Output of the runs described below. |

## The potentials

Pairs are `(x_j, t_j) = (z_{2j-1}, z_{2j})` and `k = d // 2`. A `t` is the
quantile map `F^{-1} o Phi` of a law on the line, so `log t'` is its log
Jacobian.

| Group | Name | `ell(z)` | Parameters | Minima of `H` |
|---|---|---|---|---|
| A | `exponentials` | `sum_j log t'(z_j)`, `t` for `Exp(1) + sigma N(0,1)` | `sigma` (0.5) | 1 |
| A | `funnel` | `(d-1) b tanh(z_1)` | `b` (0.2) | 1 |
| B | `centre` | `log(exp(-a |z|^2 / 2) + exp(-a d / 2))` | `a` (3) | a sphere |
| B | `grid` | `sum_{j<=p} log t'(z_j)`, `t` for `.2 N(-L, .6^2) + .5 N(0, 1.5^2) + .3 N(1.3 L, .9^2)` | `p` (2), `L` (8) | `3^p` |
| C | `gaussian` | `0` | | 1 |
| C | `lognormal` | `d log a + a sum_j z_j`, `a = sqrt(2/d)` | | 1 |
| C | `curved` | `(0.9 / sqrt k) sum_j tanh(x_j)` | | 1 |
| C | `linear` | `0.7 sum_j x_j` | | 1 |
| C | `mixture` | `log t'(z_1)`, `t` for `.25 N(-s, 1) + .75 N(s, 1)` | `s` (2.5) | 2 |
| C | `periodic` | `sum_j cos(2.5 x_j)` | | `2^k` |
| C | `seven` | seven-component mixture in two coordinates of the cosine basis | | 6 |

A case is written `name` or `name:key=value,key=value`, for example
`exponentials:sigma=0.25` or `grid:p=4,L=16`.

```python
from potentials import make_potential

potential = make_potential("funnel:b=0.2", d=16)
ell = potential.log_jacobian(z)      # differentiable to first order
H = potential(z)
ref = potential.reference(0.95)      # ref.ball_over_opt, ref.cutoff, ...
energy = potential.log_cost_numpy    # the NumPy `log c` expected by research/
```

The quantile maps are solved by bisection and carry exact first derivatives,
by implicit differentiation. `log_cost_numpy` is the energy that `ShellMap` and
`NeuralFlow` of `research/python` take, so those methods can be run on the same
potentials. That is not wired in this folder yet.

## Exact references

`potential.reference(mass)` returns the log volume of the ball image `B`, the
log of the minimum `V_star` and the cutoff `q` of the optimal region
`{H <= q}`. Nothing is sampled.

| Structure | Potentials | Method |
|---|---|---|
| sum over independent coordinates | `exponentials`, `grid`, `curved`, `periodic` | the law of `H` and the volume measure of `\|z\|^2 / 2` are convolution powers on a grid, as in `research/python/gains/references.py` |
| one or two active coordinates and a Gaussian remainder | `funnel`, `mixture`, `seven` | every cell of a table carries a centred ball of the other coordinates |
| function of `\|z\|` | `centre` | incomplete gamma functions, as in `research/python/gaps.py` |
| linear | `gaussian`, `lognormal`, `linear` | closed form: the optimum is a shifted ball |

Ball over minimum at mass .95, for the published cases (`run.py --list`):

| Group | Case | `d`: ball / minimum |
|---|---|---|
| A | `exponentials:sigma=0.5` | 16: 2.758, 32: 7.894, 64: 65.94 |
| A | `exponentials:sigma=0.25` | 16: 7.413, 32: 64.19, 64: 5264 |
| A | `funnel:b=0.2` | 16: 2.182, 32: 6.884, 64: 52.47 |
| B | `centre:a=3` | 8: 1.595, 16: 6.941 |
| B | `centre:a=2.5` | 32: 18.26, 64: 5004 |
| B | `centre:a=2.25` | 64: 202.2 |
| B | `centre:a=2` | 64: 10.62 |
| B | `grid:p=2,L=8` | 2: 2.607 |
| B | `grid:p=2,L=32` | 2: 34.33 |
| B | `grid:p=4,L=16` | 8: 112.9, 32: 176.2, 64: 199.8 |
| B | `grid:p=4,L=32` | 8: 1607, 64: 2934 |
| B | `grid:p=4,L=8` | 64: 14.77 |
| C | `lognormal` | 2: 1.856, 4: 2.135, 8: 2.362, 16: 2.520, 32: 2.616, 64: 2.668 |
| C | `curved` | 2: 1.089, 4: 1.104, 8: 1.117, 16: 1.129, 32: 1.140, 64: 1.148 |
| C | `linear` | 2: 1.231, 4: 1.518, 8: 2.326, 16: 5.517, 32: 31.47, 64: 1045 |
| C | `mixture:s=2.5` | 2: 1.093, 4: 1.130, 8: 1.162, 16: 1.191, 32: 1.215, 64: 1.235 |
| C | `periodic` | 2: 1.072, 4: 1.217, 8: 1.610, 16: 3.094, 32: 12.94, 64: 276.9 |
| C | `seven` | 32: 1.858, 128: 2.028 |

Agreement with `research/`:

- `exponentials` and `funnel`: the log volumes and the cutoff of
  `results/gains/references.csv` and `funnel_ref.csv` are reproduced to
  `1e-6` or better, in dimensions 2 to 64.
- `centre`: the ratios of `Radial` in `gaps.py` are reproduced to nine digits.
- `grid`: `research/` publishes lower bounds of ball / minimum only (2.0, 32,
  38, 608, 30, 1.7, 28 and 447 for its eight cases). The values above are
  exact and lie above those bounds. The minimum equals `3^p` times the volume
  of a `d`-ball of mass .95 to six digits when `L >= 16`.
- `curved` and `periodic`: the values agree with the tables of `research/`
  used in `research_benchmark/` to `2e-4`, which is the sampling error of
  those tables.
- `seven`: `research/` has no reference for this law. The values above are new.

## What is measured

For a fitted map `S` and the evaluated mass `m` (default .95):

| Column | Meaning |
|---|---|
| `volume_over_opt` | Volume of `S(B_m)` over the exact minimum, from uniform draws in the ball and the Jacobian identity. 1 is optimal. |
| `volume_over_opt_inverse` | The same from Gaussian probes and the inverse flow, in the regret form of `research/python/gains`. Independent of the first. |
| `ball_over_opt` | Exact ball / minimum, the starting point. |
| `gain_pct` | `100 (B - V) / (B - V_star)`: 0 is the ball, 100 the minimum. |
| `achieved_mass` | Gaussian mass of `S(B_m)` by inverse integration. It must equal `m`. |
| `misplaced_mass` | Gaussian mass of `S(B_m)` outside the optimal region. Zero exactly at the optimum. |
| `ball_check`, `ess_ball` | Monte Carlo volume of the ball over its exact value, and its effective sample size. |
| `ess_forward` | Effective sample size of the forward estimate. |

Both volume estimators weight points by `exp(H)`. When a region reaches into
zones of very large `H`, a few points carry the estimate and it is biased low.
`ball_check` far from 1 or a small effective sample size says so. The masses
are not affected.

## Running

```bash
export PYTHONPATH=src
python -m unittest discover -s rearrangement_benchmark
python rearrangement_benchmark/run.py --list
python rearrangement_benchmark/run.py --cases exponentials:sigma=0.25 funnel --dims 2 4
python rearrangement_benchmark/run.py --suite A --levels only band all
python rearrangement_benchmark/report.py
```

`--levels` sets the training masses: `only` trains at the evaluated mass
alone, `band` uniformly within `--band` (0.02) of it, and `all` uniformly on
`(0, 1)`. `--suite` runs the published cases of a group in the dimensions of
the `research/` tables, and `--dims` overrides them. The other defaults are the
settings of `notebooks/sandbox/study_exponential_gaussian_convolution.ipynb`:
sparse field, two hidden layers of 32 `tanh` units, AdamW at `5e-3`, 12 passes
over 10,000 dummy conditions with four points each, 20 RK4 steps in training
and 80 in evaluation, double precision. The batch is `1024 // d` conditions, so
the number of updates grows with the dimension and every fit uses 480,000
trajectories.

## First results

One training seed for each row, the standard budget, mass .95. `only` trains
at .95 alone and `all` on all levels. Volumes are over the exact minimum, so 1
is optimal. The last three columns are copied from `research/results`.

| Potential | `d` | Levels | Ball | This flow | Inverse estimate | Misplaced mass | Fixed flow | 80 shells | 320 shells |
|---|---|---|---|---|---|---|---|---|---|
| `exponentials:sigma=0.25` | 2 | only | 1.239 | 1.010 ± .001 | 1.009 | 0.4% | -- | -- | -- |
| `exponentials:sigma=0.5` | 16 | only | 2.758 | 1.394 ± .009 | 1.48 ± .06 | 1.0% | 1.659 | 1.206 | 1.052 |
| `funnel:b=0.2` | 16 | only | 2.182 | 3.22 ± .03 | 4.23 ± .19 | 2.9% | 1.462 | 1.211 | 1.058 |
| `centre:a=3` | 8 | only | 1.595 | 1.81 ± .16 | 1.58 ± .02 | 3.7% | -- | -- | -- |
| `grid:p=2,L=8` | 2 | only | 2.607 | 2.72 ± .15 | 3.09 ± .65 | 4.3% | -- | -- | -- |
| `lognormal` | 2 | all | 1.856 | 1.008 ± .002 | 1.008 | 0.2% | 1.017 | 1.062 | -- |
| `seven` | 2 | all | 1.363 | 1.35 ± .03 | 1.37 ± .04 | 2.6% | -- | -- | -- |

The Gaussian mass of `S(B)` is between 94.9 and 95.2% in all seven rows. The
full rows are in `results/rearrangement.csv` and `results/summary.md`.

- **Noisy exponentials, dimension 16.** The flow reaches 1.39 to 1.48 minima
  from a ball at 2.76. That is below the two flows of `research/` (1.66 and
  1.65) and above its shell maps (1.21 and 1.05).
- **Funnel, dimension 16.** The fit is worse than the ball: 3.2 to 4.2 minima
  against 2.18. The training loss, the mean of `H` over the ball, went down
  from 7.63 to 7.57 while the volume went up. In the fitted region 2.5% of the
  points lie beyond the cutoff and carry three quarters of the volume. They
  sit on the costly side at radius 5. The two estimators disagree by five
  standard errors, so the value is uncertain, but both are above the ball.
  This is one seed with the sparse field and training at .95 alone. The
  criterion, the field and the budget were not separated.
- **Costly centre and mixture grid.** No gain, as expected for an optimum with
  a hole and for nine zones.
- **Lognormal, dimension 2.** The value of `research_benchmark/` is reproduced
  (1.008).

On `grid` with `L >= 16` the volume estimates are not usable: the walls hold
most of the volume of the ball and no draw lands in them (`ball_check` is
about 0.06 in dimension 4). The misplaced mass remains valid there.

A fit takes about 5 minutes in dimension 2, 13 in dimension 8 and 30 in
dimension 16 on one core. Beyond dimension 8 the cost grows roughly in
proportion to the dimension.

## Tests

`test_benchmark.py` checks, in about 90 seconds:

- every potential against the code of `research/python` at fixed points
  (`research_values.json`), to `1e-8`;
- every gradient against finite differences;
- the references against the published volumes, the published radial ratios
  and the published mixture bounds;
- the closed forms against the convolution engine, and the two-coordinate
  quadrature against the convolution engine;
- that the cutoff holds the nominal Gaussian mass and that the minimum volume
  matches a Gaussian average, for every potential;
- both estimators on the identity, and on an exact optimum: a shift of the
  radial ranks maps the ball onto the optimal shell of `centre`, and both
  estimators return 1;
- one short training run.

`build_published.py --research <Overleaf>/research` rebuilds
`research_values.json` and `published_methods.csv` from the Overleaf project.
The benchmark itself needs nothing from that project.

## Not done yet

- Groups D (one parameter on each law) and E (twist, wall, rays, squeeze,
  star).
- The flows and the shell maps of `research/` on the same potentials. The
  report copies their published volumes instead.
- Dimensions 32 and 64 with this flow.
