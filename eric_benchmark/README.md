# Eric's five fixed transports

This folder holds the five test laws of `research/python/transfer/` in the
Overleaf project (shared in commit `ce3b2d2`, parameters pinned in `f23e8cd`),
written for this repository. Each law is an exact invertible map `T` applied to
`N(0, I_d)`. Nothing is fitted, a response is `y = T(z)`, and the minimum
volume is known.

`run.py` trains the Gaussian-preserving rearrangement of this repository on a
law and measures the region at 95%. `grid.sh` runs the comparison of training
levels and training criteria described below.

## Contents

| File | Role |
|---|---|
| `laws.py` | The five transports (`make_law`), draws from them (`Law.sample`) and `FixedTransport`, which shows a law to the trainer as a `BaseTransportPredictor`. |
| `transports.npz` | Frozen rotations and cluster parameters of `dense` and `clusters`, and eight check points per law and dimension. Unchanged copy of `research/results/transfer/transports.npz`. |
| `references.py` | Reads the ball and minimum volumes (`reference`). |
| `reference_values.csv` | Those volumes at 80, 90 and 95%, nominal and averaged over the calibration cutoff for 4,000 and 64,000 points. Unchanged copy of `research/results/transfer/references.csv`. |
| `published_methods.csv` | Volumes of the two flows and the two shell maps of the Overleaf code. Unchanged copy of `research/results/transfer/comparison.csv`. |
| `evaluate.py` | Coverage and volume of a region `T(S(B))`, at the nominal cutoff and averaged over the calibration cutoff, by two independent estimators. |
| `criteria.py` | `CriterionTrainer`: the trainer of the repository with a choice of criterion and of fixed training levels. |
| `run.py` | Trains one rearrangement per law, dimension and seed, and appends one row per cutoff. |
| `grid.sh` | Runs the comparison below in parallel and writes the table. |
| `remaining.sh` | Runs what is left after the first comparison, on the five laws and on the real data (see "Remaining fits and real data"). |
| `real.py` | Trains the rearrangement on the real-data transports of the Overleaf code and measures it with its protocol. |
| `real_baselines.py` | Runs the methods of the Overleaf code on the transports fitted on this machine. |
| `real_summary.py` | Prints the real-data rows next to the methods of the Overleaf code. |
| `report.py` | Prints the rows next to the methods of the Overleaf code. |
| `test_benchmark.py` | 40 unit tests of the laws, the draws, the stored volumes, the estimators, the criteria and the real-data runner. |

## The laws

| Name | Transport | Ball / minimum at 95%, `d` = 8 / 16 / 32 / 64 |
|---|---|---|
| `dense` | three affine couplings, each in its own random orthogonal basis | 3.78 / 3.78 / 4.11 / 4.40 |
| `clusters` | one rotated direction sent to `.46 N(-6, .93^2) + .09 N(-1.6, .69^2) + .30 N(2.8, .79^2) + .15 N(7, 1.05^2)`; the others shifted and rescaled given that coordinate; then a second rotation | 2.22 / 3.48 / 7.04 / 20.65 |
| `rings` | `T(z) = exp(g(s)) z`, `s = \|z\|^2 / d`, `g(s) = 0.95 (1 - s) / (1 + s)` | 1.35 / 1.41 / 1.37 / 1.25 |
| `tail` | first coordinate sent to `z_1 exp(0.21 z_1^2)` | 1.43 / 1.50 / 1.53 / 1.51 |
| `shear` | pairs `(x, t) -> (x, t + x^2 - 1)`, Jacobian one (null control) | 1.00 / 1.00 / 1.00 / 1.00 |

`dense` and `clusters` exist in dimensions 8, 16, 32 and 64 only, because their
rotations are the frozen ones. The other three accept any dimension.

## Use

```python
import sys
sys.path.insert(0, "eric_benchmark")
from laws import make_law
from references import reference

law = make_law("clusters", 8)
z, y = law.sample(10_000, seed=0)   # z ~ N(0, I_8), y = T(z), float64
log_c = law.log_cost(z)             # T.torch_log_cost(z) of the Overleaf code
potential = 0.5 * z.square().sum(-1) + law.log_det(z)   # H, without the constant
volumes = reference("clusters", 8, mass=0.95)           # .ball, .minimum, ...
```

`make_law(name, d)` replaces `decoder(name, d)` of the Overleaf code.
`decode`, `log_det` and `log_cost` are differentiable to first order in `z`;
`encode` is the inverse, for evaluation.

## Comparison of training levels and criteria

The comparison asked for by Eric keeps the field and the budget fixed and
changes two things.

| Choice | Value | Meaning |
|---|---|---|
| Levels | `only95` | every point of a step is drawn in the ball of mass 0.95 |
| | `levels3` | a third of the points at each of 0.5, 0.8 and 0.95, the levels of `NeuralFlow.fit` in `research/python/transfer/suite.py` |
| | `all` | six masses per step, uniform on (0, 1), a sixth of the points each |
| | `band` | six masses per step, uniform on 0.95 ± 0.02 (`TARGET`, `BAND`), a sixth of the points each. Not in the default `SCHEMES`. |
| Criterion | `mean` | mean of `log \|det D(T o S)(u)\|`, the loss of this repository. It equals the mean of the log costs `log c_T(S u)` up to a term that does not depend on `S`. |
| | `logvolume` | `log m + log mean exp(log c_T(S u))` over the points of a level, averaged over the levels of the step. This is the objective `"log"` of `research/python/flow.py`. |

Points are standard Gaussian restricted to the ball of their level, as in both
code bases. Common settings: sparse band field (one potential per pair of
adjacent coordinates), two hidden layers of 32 `tanh` units, AdamW at `5e-3`
with a cosine schedule, 1,000 steps of 480 points (480,000 trajectories), 20
RK4 steps in training and 80 in evaluation, double precision, one thread.
Evaluation uses 200,000 forward and 100,000 inverse points.

```bash
# clusters and dense, dimensions 8 and 16, seeds 0 to 3: 96 fits
nohup bash eric_benchmark/grid.sh > grid.log 2>&1 &
bash eric_benchmark/grid.sh status        # table of the fits that are finished

# later: the other laws and dimensions
DIMS="8 16" LAWS="rings tail shear" bash eric_benchmark/grid.sh
DIMS="32 64" LAWS="clusters dense rings tail shear" bash eric_benchmark/grid.sh
```

Results go to `results/comparison/`: one CSV file per fit in `runs/`, the
merged `rearrangement.csv`, the table `summary.md`, the flow weights in
`flows/`, the exact command of every fit in `commands.txt`, and the commit,
package versions and settings in `environment.txt`. A second call skips the
fits that are finished. `SEEDS`, `SCHEMES`, `CRITERIA`, `POINTS`, `JOBS` and
`NAME` are read from the environment (see the head of `grid.sh`).

One fit takes about 11 minutes of training and 13 of evaluation in dimension 8,
and 19 and 23 in dimension 16, on one core (measured on short runs), and needs
1.3 and 1.8 GB. Dimensions 32 and 64 were not timed.

Columns of a row: `coverage` is the Gaussian mass of the region (the effective
coverage; `target_coverage` is its nominal value), `ours_over_min` is `V / V*`,
`ball_over_ours` and `recovered_pct` are the gain over the ball, and `n_cal` is
0 for the nominal cutoff and the calibration size otherwise.

## Remaining fits and real data

`remaining.sh` runs what is left after the first comparison (89 of its 96 fits
were finished on the server). It compares three versions of the flow, all with
the criterion `mean` and the budget of `grid.sh` (1,000 steps of 480 points):
trained on all levels, on the band 0.95 ± 0.02, and at 0.95 only.

```bash
bash eric_benchmark/remaining.sh plan                            # what would run
nohup bash eric_benchmark/remaining.sh > remaining.log 2>&1 &    # start
bash eric_benchmark/remaining.sh status                          # tables so far
```

| Stage | Fits | What |
|---|---:|---|
| `finish` | 7 | the missing fits of the first comparison |
| `band` | 16 | `clusters` and `dense`, dimensions 8 and 16, four seeds, scheme `band` |
| `laws` | 72 | `rings`, `tail` and `shear`, dimensions 8 and 16, four seeds, schemes `only95`, `band`, `all` |
| `real` | 63 | seven real-data settings, three transports each, schemes `all`, `band`, `only` |
| `baselines` | | not run by default: the nine methods of the Overleaf code on the transports of this machine |
| `high` | 120 | not run by default: the five laws in dimensions 32 and 64 |

`STAGES` selects the stages, and every stage skips the fits that are finished.
The synthetic stages write to `results/comparison/` like `grid.sh`, the real
stage to `results/real/` (`runs/`, `flows/`, `logs/`, `runs.csv`, `summary.md`).
The head of the script lists the other settings.

### Real data

The real stage keeps the transports, the observations and the protocol of
`research/python/transfer/real_repeated.py`, which it imports from a checkout
of the Overleaf repository (`RESEARCH_CHECKOUT`, by default the folder
`2026_volume_optimal_conformal` next to this repository).

- **Transport.** A least-squares mean, residuals standardized coordinate by
  coordinate, then a six-layer RealNVP fitted by `FrozenTransport` with the
  seeds 7511, 13627 and 24943. The weights are not distributed, so each
  transport is fitted again with that code. `real.py` compares its fingerprint
  with the archived one. When they agree, it also checks that its ball has the
  archived cutoff, coverage and volume.
- **Data.** Training a flow needs the transport only. The observations are
  needed to fit the transport and for the calibration and test scores. The five
  UCI archives are downloaded by the loaders of the Overleaf code into
  `output/uci/` of the checkout. They refuse an archive whose SHA-256 is not
  the expected one. Before any fit, `real.py --prepare-only` loads every task
  and compares its row counts with the archived results.
- **Score.** A response `y` gets `G(|S^{-1} T^{-1} y|)`, the Gaussian mass of
  the ball through its latent point after the inverse flow.
- **Evaluation.** The cutoff is the `ceil((n + 1) 0.95)`-th smallest of the
  first 4,000 or 8,000 calibration scores, coverage is counted on the 4,096
  test rows, and the volume at that cutoff is integrated with the points of
  `real_repeated.py` and, from dimension 6, of `real_integration.py`.

`results/real/summary.md` gives, per task and scheme, the saving in mean volume
against the calibrated ball, its range over the three transports and the test
coverage, next to the two flows and the two shell maps of the Overleaf code.
Those columns come from its archive. If the log says that the transports
fitted here do not have the archived fingerprint, run

```bash
STAGES=baselines bash eric_benchmark/remaining.sh
```

to measure its methods on the same transports as the flow.

Not checked here: the download and the loaders. The UCI host could not be
reached from the machine where this was written, so the real stage was tested
on a stand-in task through the whole chain, including `fit_once` of the
Overleaf code. That code needs Python 3.11 or later and pandas; its pinned
versions are in `research/requirements.txt` of the checkout.

## First results: all levels pooled, one seed

Run on 30 December 2026 with the defaults of `run.py`, which are the settings
of `research_benchmark/`: criterion `mean`, one coverage level per group drawn
uniformly on `(0, 1)`, 12 epochs over 10,000 groups of four points (480,000
trajectories). A step holds `1024 // d` groups: 512 points and 948 steps in
dimension 8, 256 points and 1,884 steps in dimension 16. This is not the
`all` scheme of the comparison above, which has six levels per step.

```bash
PYTHONPATH=src python eric_benchmark/run.py --dims 8 16 \
    --n-forward 100000 --n-inverse 50000 --save-flows eric_benchmark/results/flows
```

`results/rearrangement.csv` has every row, `results/summary.md` the full table
and `results/flows/` the ten trained flows. Volumes are divided by the minimum,
so 1 is optimal. Vladimir's implementation is without conformal calibration:
the region is the image of the ball of Gaussian mass exactly 0.95. The flow
and shell columns are those of the Overleaf code: means of four seeds after
calibration with 64,000 points.

All coverage levels are optimised at the same time, by one map: every training
step mixes levels drawn uniformly on `(0, 1)`, and 95% has no special weight.
Only the evaluation is at 95%.

| Law | d | Ball | Vladimir's implementation, without conformal | Recovered %, without conformal | Flow, fixed / variable | 320 shells |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | 8 | 3.78 | 1.76 ± 0.02 | 72.5 ± 0.9 | 2.35 / 2.38 | 1.06 |
| `clusters` | 8 | 2.22 | 2.19 ± 0.04 | 2.8 ± 3.4 | 2.45 / 2.56 | 1.02 |
| `rings` | 8 | 1.35 | 1.48 ± 0.02 | -37.7 ± 5.4 | 1.36 / 1.36 | 1.00 |
| `tail` | 8 | 1.43 | 1.11 ± 0.01 | 73.9 ± 1.4 | 1.36 / 1.36 | 1.01 |
| `shear` | 8 | 1.00 | 1.000 | n/a | 1.02 / 1.01 | 1.00 |
| `dense` | 16 | 3.78 | 1.87 ± 0.03 | 68.9 ± 1.0 | 2.63 / 2.70 | 1.07 |
| `clusters` | 16 | 3.48 | 7.0 ± 0.9 | -143 ± 37 | 3.58 / 3.47 | 1.04 |
| `rings` | 16 | 1.41 | 2.24 ± 0.09 | -199 ± 21 | 1.42 / 1.42 | 1.00 |
| `tail` | 16 | 1.50 | 1.19 ± 0.01 | 62.2 ± 1.2 | 1.50 / 1.48 | 1.02 |
| `shear` | 16 | 1.00 | 1.000 | n/a | 1.01 / 1.00 | 1.00 |

The error is one Monte Carlo standard error of the evaluation at the fixed
fit. It is not a spread over seeds.

- **`dense` and `tail`.** The rearrangement closes 62 to 74% of the gap between
  the ball and the minimum. It is below both flows of the Overleaf code in
  every case and above the 320-shell map.
- **`clusters`.** In dimension 8 it stays at the ball. In dimension 16 its
  region has twice the volume of the ball. Twenty further evaluations of that
  fit (`results/clusters_d16_reevaluation.csv`, 448,000 points for each
  estimator) give 1.99 ± 0.10 ball volumes forward and 2.26 ± 0.27 inverse.
- **`rings`.** It is worse than the ball: 1.10 ball volumes in dimension 8 and
  1.58 in dimension 16.
- **`shear`.** The flow stays at the ball, which is optimal.
- **Coverage.** Between 94.91 and 95.10% in the ten fits, with a standard
  error of 0.10.
- **Calibration.** The ratios after conformal calibration agree with those
  without it within two standard errors. The two use separate evaluation
  points.

Limits of these runs:

- One seed, and one training setting. Training at 95% only and the
  `logvolume` criterion are the subject of the comparison above.
- 100,000 forward and 50,000 inverse points per cutoff. When the fit is poor
  the volume is dominated by rare points: without conformal calibration the
  forward effective sample size is 59 for `clusters` and 978 for `rings` in dimension
  16, and above 4,900 elsewhere. On `clusters` in dimension 16 the inverse estimate of the first
  evaluation, 1.40 ± 0.09 ball volumes, was too low for this reason.
- Dimension 16 uses half the points per step of dimension 8 and twice the steps.
- The fits ran in a cloud workspace with Python 3.13 and PyTorch 2.16, one
  core per fit. The flows of the Overleaf code were trained with a much
  smaller budget, 15,360 trajectories.

## Checks

```bash
PYTHONPATH=src python -m unittest discover -s eric_benchmark -v
```

About 80 seconds on one core.

- **Frozen points.** On the eight stored points of each of the 20 decoders,
  `decode`, `encode` and `log_cost` reproduce the stored values within `2e-14`.
- **Original code.** Side by side with `research.python.transfer.suite.decoder`
  on 2,000 Gaussian points per decoder, `decode`, `encode`, `log_cost` and its
  gradient agree within `1e-10` (observed `2e-13` or better). This test needs
  the Overleaf checkout next to this repository, or at `RESEARCH_CHECKOUT`, and
  is skipped otherwise.
- **Jacobian.** `log_det` equals the log determinant of the autograd Jacobian
  of `decode`, and the gradient of `log_cost` matches finite differences.
- **Density.** For `clusters`, `log_cost` equals minus the log density written
  directly from the mixture definition.
- **Draws.** The four groups of `clusters` have shares 0.459, 0.090, 0.302 and
  0.149 on 200,000 draws in dimension 8, for weights 0.46, 0.09, 0.30 and 0.15.
- **Volumes.** A Monte Carlo estimate of the ball and minimum volumes at 95% in
  dimensions 8 and 16 agrees with `reference_values.csv` for the five laws.
  This is a coarse check: its standard error is about 1% on `dense`, `clusters`
  and `tail`.

## Notes

- The normal distribution function in `clusters` goes through `erfc`.
  `torch.special.ndtr` loses the lower tail in PyTorch 2.5.1 (2% relative error
  at -8), which moved the mixture quantile by `6e-9` near `t = -6`.
- The stored volumes of `dense` are Monte Carlo values with a relative standard
  error of 0.7 to 1%. The others are quadratures.
