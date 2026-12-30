"""Volume and mass of a rearranged region ``T(S(B_r))`` for a fixed law ``T``.

Two independent estimators of the ratio ``Vol T(S(B)) / Vol T(B)``:

``forward``  integrates over the ball. With ``u`` uniform on ``B``,
             ``Vol T(S(B)) = Vol(B) E[exp(log det DT(S u) + log det DS(u))]``
             and ``log det DS(u) = (|S u|^2 - |u|^2) / 2`` for an exact
             Gaussian-preserving flow. It needs the forward map only and has
             the smaller variance.
``inverse``  is the estimator of the ``research/`` benchmark. With ``z``
             standard Gaussian and ``c = J_T / phi`` the volume cost,
             ``Vol T(S(B)) = E[c(z) 1{|S^{-1} z| <= r}]``. It needs the inverse
             map only, never uses the log-determinant identity, and so also
             checks the numerical ODE solve. The same probes give the Gaussian
             mass of ``S(B)``, which must equal the nominal mass.

Both are ratios of means on common draws, with delta-method standard errors.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

from laws import Law
from references import Reference, ball_radius, log_ball_volume


@dataclass(frozen=True)
class RatioEstimate:
    ratio: float
    standard_error: float
    effective_sample_size: float
    samples: int


@dataclass(frozen=True)
class Evaluation:
    mass: float
    forward: RatioEstimate
    inverse: RatioEstimate
    achieved_mass: float
    achieved_mass_se: float
    ball_check: float
    ratio_to_opt: float
    recovered_pct: float
    recovered_se_pct: float
    available_pct: float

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


def sample_uniform_ball(
    n: int, d: int, radius: float, generator: torch.Generator, dtype: torch.dtype
) -> torch.Tensor:
    direction = torch.randn(n, d, generator=generator, dtype=dtype)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    return radius * torch.rand(n, 1, generator=generator,
                               dtype=dtype)**(1.0 / d) * direction


def _in_batches(function, u: torch.Tensor, batch: int) -> torch.Tensor:
    return torch.cat([function(u[i:i + batch]) for i in range(0, len(u), batch)])


@torch.no_grad()
def forward_ratio(
    push,
    law: Law,
    mass: float,
    n: int,
    seed: int,
    dtype: torch.dtype = torch.float64,
    batch: int = 8192
) -> tuple[RatioEstimate, float]:
    """Return the ratio estimate and the Monte Carlo log volume of ``T(B)``."""
    generator = torch.Generator().manual_seed(seed)
    radius = ball_radius(law.d, mass)
    u = sample_uniform_ball(n, law.d, radius, generator, dtype)
    moved = _in_batches(push, u, batch)
    log_ball = law.log_det(u)
    log_moved = law.log_det(moved) + 0.5 * (moved.square().sum(-1) - u.square().sum(-1))
    estimate = _ratio(log_moved, log_ball)
    log_volume_ball = (
        log_ball_volume(law.d, radius**2) + float(torch.logsumexp(log_ball, 0)) -
        math.log(n)
    )
    return estimate, log_volume_ball


@torch.no_grad()
def inverse_ratio(
    pull,
    law: Law,
    mass: float,
    n: int,
    seed: int,
    dtype: torch.dtype = torch.float64,
    batch: int = 8192
) -> tuple[RatioEstimate, float, float]:
    """Return the ratio estimate, the Gaussian mass of ``S(B)`` and its error."""
    generator = torch.Generator().manual_seed(seed)
    radius = ball_radius(law.d, mass)
    z = torch.randn(n, law.d, generator=generator, dtype=dtype)
    source = _in_batches(pull, z, batch)
    inside_moved = source.norm(dim=-1) <= radius
    inside_ball = z.norm(dim=-1) <= radius
    cost = law.log_cost(z)
    minus_infinity = torch.full_like(cost, -math.inf)
    estimate = _ratio(
        torch.where(inside_moved, cost, minus_infinity),
        torch.where(inside_ball, cost, minus_infinity)
    )
    achieved = float(inside_moved.double().mean())
    return estimate, achieved, math.sqrt(max(achieved * (1.0 - achieved), 0.0) / n)


def evaluate(
    push,
    pull,
    law: Law,
    ref: Reference,
    n_forward: int = 200_000,
    n_inverse: int = 100_000,
    seed: int = 0,
    dtype: torch.dtype = torch.float64
) -> Evaluation:
    """Evaluate a latent map given by its forward and inverse functions."""
    forward, log_volume_ball = forward_ratio(
        push, law, ref.mass, n_forward, seed, dtype
    )
    inverse, achieved, achieved_se = inverse_ratio(
        pull, law, ref.mass, n_inverse, seed + 1, dtype
    )
    available = ref.available_gain
    recovered = (1.0 - forward.ratio) / available if available > 0 else float("nan")
    recovered_se = forward.standard_error / available if available > 0 else float("nan")
    return Evaluation(
        mass=ref.mass,
        forward=forward,
        inverse=inverse,
        achieved_mass=achieved,
        achieved_mass_se=achieved_se,
        ball_check=math.exp(log_volume_ball - ref.log_volume_ball),
        ratio_to_opt=forward.ratio * ref.ball_over_opt,
        recovered_pct=100.0 * recovered,
        recovered_se_pct=100.0 * recovered_se,
        available_pct=100.0 * available,
    )
