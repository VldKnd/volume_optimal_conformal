# Eric's five fixed transports

This folder holds the five test laws of `research/python/transfer/` in the
Overleaf project (shared in commit `ce3b2d2`, parameters pinned in `f23e8cd`),
written for this repository. Each law is an exact invertible map `T` applied to
`N(0, I_d)`. Nothing is fitted, a response is `y = T(z)`, and the minimum
volume is known.

Only the laws and their checks are here. No rearrangement is trained or
evaluated in this folder yet.

## Contents

| File | Role |
|---|---|
| `laws.py` | The five transports (`make_law`), draws from them (`Law.sample`) and `FixedTransport`, which shows a law to the trainer as a `BaseTransportPredictor`. |
| `transports.npz` | Frozen rotations and cluster parameters of `dense` and `clusters`, and eight check points per law and dimension. Unchanged copy of `research/results/transfer/transports.npz`. |
| `references.py` | Reads the ball and minimum volumes (`reference`). |
| `reference_values.csv` | Those volumes at 80, 90 and 95%, nominal and averaged over the calibration cutoff for 4,000 and 64,000 points. Unchanged copy of `research/results/transfer/references.csv`. |
| `test_benchmark.py` | 19 unit tests of the laws, the draws and the stored volumes. |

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

## Checks

```bash
PYTHONPATH=src python -m unittest discover -s eric_benchmark -v
```

About ten seconds on two cores.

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
