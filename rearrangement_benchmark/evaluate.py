"""Volume and mass of a rearranged region ``S(B_m)`` for a test potential.

For a map ``S`` that preserves the Gaussian law, the response volume of the
region is ``V = int_{S(B_m)} exp(ell) dz``. Two independent estimators of
``V / V_star`` are returned, with ``V_star`` the exact minimum of
``reference_volumes.py``.

``forward``  integrates over the ball. With ``u`` uniform on ``B_m``,
             ``V = Vol(B_m) E[exp(ell(S u) + log det DS(u))]`` and
             ``log det DS(u) = (|S u|^2 - |u|^2) / 2``. It needs the forward
             map only.
``inverse``  uses Gaussian probes ``z`` and the membership ``|S^{-1} z| <= r_m``.
             Both regions have Gaussian mass ``m``, so

                 V / V_star = 1 + E[|exp(H(z) - q) - 1| 1{exactly one region
                                    contains z}] (2 pi)^(d/2) exp(q) / V_star,

             the estimator of ``research/python/gains``. It needs the inverse
             map only and never uses the log-determinant identity, so it also
             checks the numerical ODE solve.

The same Gaussian probes give the Gaussian mass of ``S(B_m)``, which must
equal ``m``, and the mass of ``S(B_m)`` outside the optimal region
``{H <= q}``, which is zero exactly at the optimum.

Both estimators weight points by ``exp(H)``. When a region reaches into zones
of very large ``H`` a few points carry the estimate: the effective sample
sizes say when to distrust it.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

from potentials import LOG_2PI, Potential
from reference_volumes import Reference, ball_radius, log_ball_volume


@dataclass(frozen=True)
class Evaluation:
    mass: float
    # Forward estimate of V / V_star, its standard error and effective sample size.
    volume_over_opt: float
    volume_over_opt_se: float
    ess_forward: float
    # Monte Carlo volume of the ball image over its exact value (should be one).
    ball_check: float
    ess_ball: float
    # Inverse estimate of V / V_star.
    volume_over_opt_inverse: float
    volume_over_opt_inverse_se: float
    # Gaussian mass of S(B), and of the part of S(B) outside the optimal region.
    achieved_mass: float
    achieved_mass_se: float
    misplaced_mass: float
    misplaced_mass_se: float
    # Share of the available gain: 100 (B - V) / (B - V_star).
    gain_pct: float
    gain_se_pct: float

    def as_row(self) -> dict[str, float]:
        return asdict(self)


def sample_uniform_ball(
    n: int, d: int, radius: float, generator: torch.Generator, dtype: torch.dtype
) -> torch.Tensor:
    direction = torch.randn(n, d, generator=generator, dtype=dtype)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    return radius * torch.rand(n, 1, generator=generator,
                               dtype=dtype)**(1.0 / d) * direction


def _in_batches(function, u: torch.Tensor, batch: int) -> torch.Tensor:
    return torch.cat([function(u[i:i + batch]) for i in range(0, len(u), batch)])


def _log_mean(log_weights: torch.Tensor) -> tuple[float, float, float]:
    """``log`` of the mean of ``exp(log_weights)``, its relative error and ESS."""
    weights = torch.exp(log_weights - log_weights.max())
    n = weights.numel()
    mean = weights.mean()
    relative = float(weights.std() / (mean * math.sqrt(n)))
    effective = float(weights.sum()**2 / weights.square().sum())
    return float(torch.log(mean) + log_weights.max()), relative, effective


@torch.no_grad()
def forward_volume(
    push,
    potential: Potential,
    mass: float,
    n: int,
    seed: int,
    dtype: torch.dtype = torch.float64,
    batch: int = 4096,
) -> dict[str, float]:
    """Log volume of ``S(B_m)`` and of ``B_m`` itself from uniform draws in the ball."""
    generator = torch.Generator().manual_seed(seed)
    radius = ball_radius(potential.d, mass)
    u = sample_uniform_ball(n, potential.d, radius, generator, dtype)
    moved = _in_batches(push, u, batch)
    shift = 0.5 * (moved.square().sum(-1) - u.square().sum(-1))
    log_moved, error, effective = _log_mean(potential.log_jacobian(moved) + shift)
    log_ball, _, effective_ball = _log_mean(potential.log_jacobian(u))
    unit = log_ball_volume(potential.d, radius**2)
    return {
        "log_volume": unit + log_moved,
        "relative_error": error,
        "ess": effective,
        "log_volume_ball": unit + log_ball,
        "ess_ball": effective_ball,
    }


@torch.no_grad()
def inverse_probes(
    pull,
    potential: Potential,
    ref: Reference,
    n: int,
    seed: int,
    dtype: torch.dtype = torch.float64,
    batch: int = 4096,
) -> dict[str, float]:
    """Regret form of ``V / V_star`` and the two masses, from Gaussian probes."""
    generator = torch.Generator().manual_seed(seed)
    z = torch.randn(n, potential.d, generator=generator, dtype=dtype)
    source = _in_batches(pull, z, batch)
    inside = source.norm(dim=-1) <= ball_radius(potential.d, ref.mass)
    energy = potential(z)
    optimal = energy <= ref.cutoff
    # (2 pi)^(d/2) exp(q) / V_star, the volume cost at the cutoff over the minimum.
    scale = math.exp(ref.cutoff + 0.5 * potential.d * LOG_2PI - ref.log_volume_opt)
    regret = scale * torch.expm1(energy - ref.cutoff).abs() * (inside != optimal)
    misplaced = (inside & ~optimal).double()
    achieved = float(inside.double().mean())
    return {
        "ratio": 1.0 + float(regret.mean()),
        "ratio_se": float(regret.std() / math.sqrt(n)),
        "achieved_mass": achieved,
        "achieved_mass_se": math.sqrt(max(achieved * (1.0 - achieved), 0.0) / n),
        "misplaced_mass": float(misplaced.mean()),
        "misplaced_mass_se": float(misplaced.std() / math.sqrt(n)),
    }


def evaluate(
    push,
    pull,
    potential: Potential,
    ref: Reference,
    n_forward: int = 100_000,
    n_inverse: int = 50_000,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
) -> Evaluation:
    """Evaluate a latent map given by its forward and inverse functions."""
    forward = forward_volume(push, potential, ref.mass, n_forward, seed, dtype)
    inverse = inverse_probes(pull, potential, ref, n_inverse, seed + 1, dtype)
    ratio = math.exp(forward["log_volume"] - ref.log_volume_opt)
    ratio_se = ratio * forward["relative_error"]
    room = ref.ball_over_opt - 1.0
    if room > 1e-9:
        gain = 100.0 * (ref.ball_over_opt - ratio) / room
        gain_se = 100.0 * ratio_se / room
    else:
        gain = gain_se = float("nan")
    return Evaluation(
        mass=ref.mass,
        volume_over_opt=ratio,
        volume_over_opt_se=ratio_se,
        ess_forward=forward["ess"],
        ball_check=math.exp(forward["log_volume_ball"] - ref.log_volume_ball),
        ess_ball=forward["ess_ball"],
        volume_over_opt_inverse=inverse["ratio"],
        volume_over_opt_inverse_se=inverse["ratio_se"],
        achieved_mass=inverse["achieved_mass"],
        achieved_mass_se=inverse["achieved_mass_se"],
        misplaced_mass=inverse["misplaced_mass"],
        misplaced_mass_se=inverse["misplaced_mass_se"],
        gain_pct=gain,
        gain_se_pct=gain_se,
    )
