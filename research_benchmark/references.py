"""Reference volumes at a given Gaussian mass: the transported ball and the optimum.

Volumes are Lebesgue volumes in response space, returned in natural logs.
Closed forms or one-dimensional quadratures are used where they exist:

``gaussian``   the ball is optimal;
``lognormal``  the optimal latent set is a ball centred at ``-a 1``;
``linear``     the optimal latent set is a ball centred at ``-0.7`` on every
               first coordinate of a pair;
``mixture``    slices along the first coordinate, valid in any dimension.

For ``bend`` and ``periodic`` the minimum has no closed form. Their values are
read from ``reference_values.csv``, which ``build_reference.py`` fills from the
tables of the ``research/`` benchmark (see the provenance columns).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import gammaln, hyp0f1, logsumexp
from scipy.stats import chi2, ncx2

from laws import MIXTURE_SHIFT, mixture_cdf, mixture_energy, mixture_sf

HERE = Path(__file__).resolve().parent
VALUES_FILE = HERE / "reference_values.csv"
METHODS_FILE = HERE / "reference_methods.csv"


@dataclass(frozen=True)
class Reference:
    law: str
    d: int
    mass: float
    log_volume_ball: float
    log_volume_opt: float
    ball_source: str
    opt_source: str

    @property
    def ball_over_opt(self) -> float:
        return math.exp(self.log_volume_ball - self.log_volume_opt)

    @property
    def available_gain(self) -> float:
        """Largest possible relative reduction of the ball volume."""
        return 1.0 - math.exp(self.log_volume_opt - self.log_volume_ball)


def ball_radius(d: int, mass: float) -> float:
    return float(math.sqrt(chi2.ppf(mass, d)))


def log_ball_volume(d: int, squared_radius: float) -> float:
    return 0.5 * d * math.log(math.pi * squared_radius) - float(gammaln(1.0 + d / 2.0))


def _log_tilted_ball(d: int, squared_radius: float, noncentrality: float) -> float:
    """``log int_{|z|^2 <= s} exp(delta . z) dz`` with ``|delta|^2`` given."""
    return log_ball_volume(d, squared_radius) + math.log(
        hyp0f1(1.0 + d / 2.0, noncentrality * squared_radius / 4.0)
    )


def _shifted_ball_pair(d: int, mass: float,
                       noncentrality: float) -> tuple[float, float]:
    """Ball and optimum for a log Jacobian linear in ``z``.

    With ``log J = c + delta . z`` the cost is ordered by ``|z + delta|``, so
    the optimal set is the ball centred at ``-delta`` whose Gaussian mass is
    ``mass``. Both integrals reduce to the same Bessel-type series.
    """
    central = float(chi2.ppf(mass, d))
    shifted = float(ncx2.ppf(mass, d, noncentrality))
    return (
        _log_tilted_ball(d, central, noncentrality),
        _log_tilted_ball(d, shifted, noncentrality) - noncentrality,
    )


def _mixture_pair(d: int, mass: float, points: int = 400_001) -> tuple[float, float]:
    """Slice both regions along the first response coordinate ``x``.

    The density is ``f_1(x) phi_{d-1}(y)``. Its highest-density region is
    ``{h(x) + |y|^2 / 2 <= q}`` and the transported ball is
    ``{z_1(x)^2 + |y|^2 <= r^2}``; each slice is a ``(d-1)``-ball.
    """
    x = torch.linspace(
        -MIXTURE_SHIFT - 12.0, MIXTURE_SHIFT + 12.0, points, dtype=torch.float64
    )
    step = float(x[1] - x[0])
    energy = mixture_energy(x).numpy()
    lower, upper = mixture_cdf(x), mixture_sf(x)
    tiny = torch.finfo(torch.float64).tiny
    code = torch.where(
        lower <= 0.5, torch.special.ndtri(lower.clamp_min(tiny)),
        -torch.special.ndtri(upper.clamp_min(tiny))
    ).numpy()
    density = np.exp(-energy) / math.sqrt(2.0 * math.pi)
    log_unit = log_ball_volume(d - 1, 1.0)

    def log_slices(squared_radii: np.ndarray) -> float:
        positive = squared_radii > 0
        terms = 0.5 * (d - 1) * np.log(squared_radii[positive])
        return float(logsumexp(terms)) + log_unit + math.log(step)

    def covered(q: float) -> float:
        return float(
            np.sum(density * chi2.cdf(np.maximum(2.0 * (q - energy), 0.0), d - 1)) *
            step
        )

    low = float(energy.min())
    q = brentq(
        lambda s: covered(s) - mass, low + 1e-12, low + 60.0 + 2.0 * d, xtol=1e-13
    )
    radius2 = float(chi2.ppf(mass, d))
    return log_slices(radius2 - code**2), log_slices(2.0 * (q - energy))


def exact_reference(law: str, d: int, mass: float = 0.95) -> Reference | None:
    """Reference computed here, or ``None`` when only a table is available."""
    if law == "gaussian":
        value = log_ball_volume(d, chi2.ppf(mass, d))
        pair, note = (value, value), "closed form"
    elif law == "lognormal":
        a = math.sqrt(2.0 / d)
        ball, opt = _shifted_ball_pair(d, mass, a * a * d)
        pair, note = (ball + d * math.log(a), opt + d * math.log(a)), "closed form"
    elif law == "linear":
        pair, note = _shifted_ball_pair(d, mass, 0.49 * (d // 2)), "closed form"
    elif law == "mixture":
        pair, note = _mixture_pair(d, mass), "quadrature along the first coordinate"
    else:
        return None
    return Reference(law, d, mass, pair[0], pair[1], note, note)


@lru_cache(None)
def _table() -> dict[tuple[str, int, float], Reference]:
    rows = {}
    if not VALUES_FILE.exists():
        return rows
    with VALUES_FILE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["law"], int(row["d"]), round(float(row["mass"]), 6))
            rows[key] = Reference(
                row["law"],
                int(row["d"]),
                float(row["mass"]),
                float(row["log_volume_ball"]),
                float(row["log_volume_opt"]),
                row["ball_source"],
                row["opt_source"],
            )
    return rows


def reference(law: str, d: int, mass: float = 0.95) -> Reference:
    """Exact reference when one exists, the tabulated one otherwise."""
    exact = exact_reference(law, d, mass)
    if exact is not None:
        return exact
    key = (law, d, round(mass, 6))
    if key not in _table():
        raise KeyError(
            f"No reference volume for {law} in dimension {d} at mass {mass}. "
            "Add it to reference_values.csv."
        )
    return _table()[key]


def other_methods(law: str, d: int) -> list[dict[str, str]]:
    """Results of the ``research/`` benchmark for the same law and dimension."""
    if not METHODS_FILE.exists():
        return []
    with METHODS_FILE.open(newline="") as handle:
        return [
            row for row in csv.DictReader(handle)
            if row["law"] == law and int(row["d"]) == d
        ]
