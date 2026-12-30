"""Volume and coverage of a rearranged region ``T(S(B))`` for a fixed law ``T``.

The region is evaluated for three cutoffs: the nominal mass ``m`` (calibration
size 0), and the conformal cutoff from 4,000 or 64,000 calibration points. In
the second case the cutoff mass ``Q`` is random, ``Beta(k, n + 1 - k)`` with
``k = ceil((n + 1) m)``, and the volume is the average of ``Vol T(S(B_Q))``.
A point of Gaussian rank ``u`` then counts with the weight ``w(u) = P(Q >= u)``;
at the nominal cutoff ``w`` is the indicator of ``u <= m``.

Two independent estimators of ``Vol T(S(B)) / Vol T(B)``, as in
``research_benchmark/evaluate.py``:

``forward``  integrates over a ball with points ``u`` of density ``p`` on it,
             ``Vol = E[w exp(log det DT(S u) + log det DS(u)) / p(u)]``,
             with ``log det DS(u) = (|S u|^2 - |u|^2) / 2`` for an exact
             Gaussian-preserving flow. It needs the forward map only and is
             the one reported. Half of the points are uniform on the ball and
             half are Gaussian restricted to it. Uniform points alone miss
             the centre in high dimension, which holds a third of the volume
             of the ``rings`` ball in dimension 16.
``inverse``  uses Gaussian probes ``z`` and the cost ``c`` of the law,
             ``Vol = E[c(z) w(rank of S^{-1} z)]``. It needs the inverse map
             only and never uses the determinant identity, so it checks the
             ODE solve. The same probes give the coverage ``E[w]`` of the
             region, which must equal ``m``, or ``k / (n + 1)`` after
             calibration.

Both are ratios of means on common draws, with delta-method standard errors.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.stats import chi2

from laws import Law
from references import (
    ball_radius, cutoff_upper_bound, cutoff_weights, log_ball_volume, reference
)

CALIBRATION_SIZE_OF_REFERENCE = 64000  # the nominal fields do not depend on it


@dataclass(frozen=True)
class RatioEstimate:
    ratio: float
    standard_error: float
    effective_sample_size: float
    samples: int


@dataclass(frozen=True)
class Evaluation:
    mass: float
    n_cal: int
    target_coverage: float
    coverage: float
    coverage_se: float
    forward: RatioEstimate
    inverse: RatioEstimate
    ball_check: float
    ball_over_min: float
    ours_over_min: float
    ours_over_min_se: float
    ball_over_ours: float
    recovered_pct: float
    recovered_se_pct: float

    def as_row(self) -> dict[str, float]:
        row = {
            key: value
            for key, value in asdict(self).items() if not isinstance(value, dict)
        }
        for name in ("forward", "inverse"):
            estimate: RatioEstimate = getattr(self, name)
            row[f"ratio_{name}"] = estimate.ratio
            row[f"ratio_{name}_se"] = estimate.standard_error
            row[f"ess_{name}"] = estimate.effective_sample_size
        return row


def _ratio(log_numerator: torch.Tensor, log_denominator: torch.Tensor) -> RatioEstimate:
    """Ratio of means of ``exp`` of two paired log-weight vectors."""
    shift = torch.maximum(
        log_numerator[torch.isfinite(log_numerator)].max(),
        log_denominator[torch.isfinite(log_denominator)].max(),
    )
    top, bottom = torch.exp(log_numerator - shift), torch.exp(log_denominator - shift)
    ratio = top.sum() / bottom.sum()
    residual = top - ratio * bottom
    n = top.numel()
    error = residual.std() / (math.sqrt(n) * bottom.mean())
    effective = top.sum()**2 / top.square().sum().clamp_min(torch.finfo(top.dtype).tiny)
    return RatioEstimate(float(ratio), float(error), float(effective), n)


def sample_ball(
    n: int, d: int, mass: float, generator: torch.Generator, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Points of the ball ``B`` of Gaussian mass ``mass`` and their log density.

    The first half is uniform on ``B``. The second half is standard Gaussian
    restricted to ``B``. The density is that of the equal mixture.
    """
    radius = ball_radius(d, mass)
    direction = torch.randn(n, d, generator=generator, dtype=dtype)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    level = torch.rand(n, generator=generator, dtype=dtype)
    uniform = radius * level**(1.0 / d)
    gaussian = torch.from_numpy(np.sqrt(chi2.ppf(mass * level.numpy(), d)))
    first = torch.arange(n) < n // 2
    u = torch.where(first, uniform, gaussian)[:, None] * direction
    log_uniform = -log_ball_volume(d, radius**2)
    log_gaussian = -0.5 * (
        d * math.log(2.0 * math.pi) + u.square().sum(-1)
    ) - math.log(mass)
    log_density = math.log(0.5) + torch.logaddexp(
        torch.full_like(log_gaussian, log_uniform), log_gaussian
    )
    return u, log_density


def _in_batches(function, u: torch.Tensor, batch: int) -> torch.Tensor:
    return torch.cat([function(u[i:i + batch]) for i in range(0, len(u), batch)])


def _log_weights(rank: np.ndarray, mass: float, n_cal: int) -> torch.Tensor:
    with np.errstate(divide="ignore"):
        return torch.from_numpy(np.log(cutoff_weights(rank, mass, n_cal)))


def _gaussian_rank(points: torch.Tensor) -> np.ndarray:
    """Gaussian mass of the centred ball through each point."""
    return chi2.cdf(points.square().sum(-1).numpy(), points.shape[-1])


@torch.no_grad()
def forward_ratios(
    push,
    law: Law,
    mass: float,
    calibrations: tuple[int, ...],
    n: int,
    seed: int,
    dtype: torch.dtype = torch.float64,
    batch: int = 8192
) -> dict[int, tuple[RatioEstimate, float]]:
    """Ratio estimate and Monte Carlo log volume of the ball, per calibration size.

    The nominal cutoff uses ``n`` points of ``B_m``. The calibrated cutoffs
    share ``n`` points of a larger ball that contains the cutoff with
    probability ``1 - 1e-12``.
    """
    results = {}
    groups = [[size for size in calibrations if size == 0],
              [size for size in calibrations if size > 0]]
    for index, group in enumerate(groups):
        if not group:
            continue
        generator = torch.Generator().manual_seed(seed + 2 * index)
        top = max(cutoff_upper_bound(mass, size) for size in group)
        u, log_density = sample_ball(n, law.d, top, generator, dtype)
        moved = _in_batches(push, u, batch)
        log_ball = law.log_det(u) - log_density
        log_moved = law.log_det(moved) + 0.5 * (
            moved.square().sum(-1) - u.square().sum(-1)
        ) - log_density
        rank = _gaussian_rank(u)
        for size in group:
            log_weight = _log_weights(rank, mass, size)
            log_volume_ball = float(
                torch.logsumexp(log_ball + log_weight, 0)
            ) - math.log(n)
            results[size] = (
                _ratio(log_moved + log_weight, log_ball + log_weight), log_volume_ball
            )
    return results


@torch.no_grad()
def inverse_ratios(
    pull,
    law: Law,
    mass: float,
    calibrations: tuple[int, ...],
    n: int,
    seed: int,
    dtype: torch.dtype = torch.float64,
    batch: int = 8192
) -> dict[int, tuple[RatioEstimate, float, float]]:
    """Ratio estimate, coverage of the region and its standard error."""
    generator = torch.Generator().manual_seed(seed)
    z = torch.randn(n, law.d, generator=generator, dtype=dtype)
    rank_moved = _gaussian_rank(_in_batches(pull, z, batch))
    rank_ball = _gaussian_rank(z)
    cost = law.log_cost(z)
    results = {}
    for size in calibrations:
        weight = cutoff_weights(rank_moved, mass, size)
        estimate = _ratio(
            cost + _log_weights(rank_moved, mass, size),
            cost + _log_weights(rank_ball, mass, size)
        )
        results[size] = (
            estimate, float(weight.mean()), float(weight.std() / math.sqrt(n))
        )
    return results


def evaluate(
    push,
    pull,
    law: Law,
    mass: float = 0.95,
    calibrations: tuple[int, ...] = (0, 4000, 64000),
    n_forward: int = 200_000,
    n_inverse: int = 100_000,
    seed: int = 0,
    dtype: torch.dtype = torch.float64
) -> list[Evaluation]:
    """Evaluate a latent map given by its forward and inverse functions."""
    forward = forward_ratios(push, law, mass, calibrations, n_forward, seed, dtype)
    inverse = inverse_ratios(pull, law, mass, calibrations, n_inverse, seed + 1, dtype)
    evaluations = []
    for size in calibrations:
        ref = reference(law.name, law.d, mass, size or CALIBRATION_SIZE_OF_REFERENCE)
        ball, minimum = ref.pair(calibrated=size > 0)
        estimate, log_volume_ball = forward[size]
        available = 1.0 - minimum / ball
        # Nothing can be recovered when the ball is already optimal.
        scale = 100.0 / available if available > 1e-9 else float("nan")
        evaluations.append(
            Evaluation(
                mass=mass,
                n_cal=size,
                target_coverage=ref.target_coverage if size else mass,
                coverage=inverse[size][1],
                coverage_se=inverse[size][2],
                forward=estimate,
                inverse=inverse[size][0],
                ball_check=math.exp(log_volume_ball - math.log(ball)),
                ball_over_min=ball / minimum,
                ours_over_min=estimate.ratio * ball / minimum,
                ours_over_min_se=estimate.standard_error * ball / minimum,
                ball_over_ours=1.0 / estimate.ratio,
                recovered_pct=scale * (1.0 - estimate.ratio),
                recovered_se_pct=scale * estimate.standard_error,
            )
        )
    return evaluations
