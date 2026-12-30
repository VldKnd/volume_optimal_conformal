"""Ball and minimum volumes of the five laws, copied from the Overleaf repository.

``reference_values.csv`` is ``research/results/transfer/references.csv`` and
``published_methods.csv`` is ``comparison.csv`` of the same folder. For a
law, a dimension and a nominal mass ``m`` it gives the volume of ``T(B_m)``,
with ``B_m`` the centred ball of Gaussian mass ``m``, and the minimum volume of
a region of mass ``m``. The calibrated columns average both over the conformal
cutoff, whose mass follows ``Beta(k, n + 1 - k)`` with ``k = ceil((n + 1) m)``
for ``n`` calibration points.

The values are exact (quadrature) except for ``dense``, where they are Monte
Carlo estimates with the relative standard error stored next to them.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import betaincc, gammaln
from scipy.stats import beta, chi2

HERE = Path(__file__).resolve().parent
VALUES_FILE = HERE / "reference_values.csv"
METHODS_FILE = HERE / "published_methods.csv"
MASSES = (0.80, 0.90, 0.95)
CALIBRATION_SIZES = (4000, 64000)


def ball_radius(d: int, mass: float) -> float:
    return float(math.sqrt(chi2.ppf(mass, d)))


def log_ball_volume(d: int, squared_radius: float) -> float:
    return 0.5 * d * math.log(math.pi * squared_radius) - float(gammaln(1.0 + d / 2.0))


def calibration_count(mass: float, n: int) -> int:
    """Index ``k = ceil((n + 1) m)`` of the calibration score used as cutoff."""
    return math.ceil((n + 1) * mass)


def cutoff_weights(rank: np.ndarray, mass: float, n: int) -> np.ndarray:
    """Probability that a point of Gaussian rank ``rank`` is in the region.

    With ``n = 0`` the cutoff is the nominal mass and the weight is an
    indicator. Otherwise the cutoff ``Q`` follows ``Beta(k, n + 1 - k)`` and
    the weight is ``P(Q >= rank)``, as in ``research/python/transfer``.
    """
    if n == 0:
        return (rank <= mass).astype(float)
    k = calibration_count(mass, n)
    return betaincc(k, n + 1 - k, rank)


def cutoff_upper_bound(mass: float, n: int, tail: float = 1e-12) -> float:
    """A mass that the cutoff exceeds with probability ``tail`` only."""
    if n == 0:
        return mass
    k = calibration_count(mass, n)
    return float(beta.isf(tail, k, n + 1 - k))


@dataclass(frozen=True)
class Reference:
    name: str
    d: int
    mass: float
    n: int  # calibration size of the two calibrated fields
    ball: float  # volume of T(B_m) at the nominal mass
    minimum: float  # minimum volume at the nominal mass
    calibrated_ball: float  # the same two, averaged over the calibration cutoff
    calibrated_minimum: float
    exact: bool  # quadrature (True) or Monte Carlo (False)
    relative_error: float  # largest stored relative error of the calibrated pair

    def pair(self, calibrated: bool) -> tuple[float, float]:
        """Ball and minimum volume, nominal or averaged over the cutoff."""
        if calibrated:
            return self.calibrated_ball, self.calibrated_minimum
        return self.ball, self.minimum

    @property
    def target_coverage(self) -> float:
        """Expected coverage after calibration, ``k / (n + 1)``."""
        return calibration_count(self.mass, self.n) / (self.n + 1)


@lru_cache(maxsize=None)
def _table() -> dict[tuple[str, int, float, int], Reference]:
    table = {}
    with VALUES_FILE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["family"], int(row["d"]), float(row["m"]), int(row["n"]))
            table[key] = Reference(
                name=key[0],
                d=key[1],
                mass=key[2],
                n=key[3],
                ball=float(row["ball"]),
                minimum=float(row["best"]),
                calibrated_ball=float(row["cal_ball"]),
                calibrated_minimum=float(row["cal_best"]),
                exact=row["diagnostic"] != "relative_se",
                relative_error=max(float(row["rel_ball"]), float(row["rel_best"])),
            )
    return table


def reference(name: str, d: int, mass: float = 0.95, n: int = 64000) -> Reference:
    """Reference volumes of law ``name`` in dimension ``d`` at nominal ``mass``.

    ``n`` is the calibration size of the two calibrated fields. The nominal
    fields do not depend on it.
    """
    key = (name, d, mass, n)
    if key not in _table():
        raise KeyError(
            f"No reference for {key}. Masses are {MASSES}, calibration sizes "
            f"{CALIBRATION_SIZES} and dimensions 8, 16, 32 and 64."
        )
    return _table()[key]


def published_methods(name: str, d: int, mass: float, n: int) -> dict[str, float]:
    """Volume over the calibrated minimum for the methods of the Overleaf code.

    Keys are ``ball``, ``80`` and ``320`` (shell maps), ``shared`` and
    ``nested`` (the two flows of ``research/python/flow.py``).
    """
    with METHODS_FILE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["family"], int(row["d"]), float(row["coverage"]),
                   int(row["n_cal"]))
            if key == (name, d, mass, n):
                found = {"ball": float(row["ball_over_cal_oracle"])}
                for method in ("80", "320", "shared", "nested"):
                    found[method] = float(row[f"{method}_over_cal_oracle"])
                return found
    raise KeyError(f"No published row for {(name, d, mass, n)}.")
