"""Exact volumes for a test potential: the image of the ball and the minimum.

A potential is a function ``ell`` on the latent space, read as the log Jacobian
of a frozen transport ``T``, and ``H(z) = |z|^2 / 2 + ell(z)``. For a Gaussian
mass ``m`` this module returns

    B      = Vol T(B_m)          = int_{|z| <= r_m} exp(ell) dz,
    V_star = min Vol T(A)        = int_{H <= q_m}  exp(ell) dz,   gamma(H <= q_m) = m,

in natural logs, together with the cutoff ``q_m``. Nothing is sampled. Three
structures cover the potentials of ``potentials.py``:

``direct``     at most two active coordinates, tabulated on a grid, and a
               Gaussian remainder: every cell of the table carries a centred
               ball of the remaining coordinates;
``convolved``  a sum over independent coordinates: the law of ``H`` and the
               volume measure of ``|z|^2 / 2`` are convolution powers, computed
               on a regular grid by FFT, as in ``research/python/gains/references.py``;
``radial``     a function of ``|z|``: incomplete gamma functions, as in
               ``research/python/gaps.py``.

Linear potentials have the closed form ``shifted_ball``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.optimize import brentq
from scipy.special import (gammainc, gammaincc, gammaincinv, gammaln, hyp0f1, logsumexp)
from scipy.stats import chi2, ncx2

LOG_2PI = math.log(2.0 * math.pi)


@dataclass(frozen=True)
class Reference:
    """Ball and minimum volume of one potential at one Gaussian mass."""

    potential: str
    d: int
    mass: float
    log_volume_ball: float
    log_volume_opt: float
    cutoff: float
    method: str

    @property
    def ball_over_opt(self) -> float:
        return math.exp(self.log_volume_ball - self.log_volume_opt)

    @property
    def available_gain(self) -> float:
        """Largest possible relative reduction of the ball volume."""
        return 1.0 - math.exp(self.log_volume_opt - self.log_volume_ball)


@dataclass(frozen=True)
class Table:
    """A block of latent coordinates ``u`` discretised into cells.

    ``energy``       ``|u|^2 / 2 + ell(u)``, the contribution of the block to ``H``;
    ``half_square``  ``|u|^2 / 2``;
    ``probability``  Gaussian mass of each cell;
    ``volume``       ``exp(ell(u)) du``, the response volume of each cell.

    Any parametrisation of the block may be used. A quantile transport is
    tabulated on its response coordinate, where the cells have constant volume.
    """

    energy: np.ndarray
    half_square: np.ndarray
    probability: np.ndarray
    volume: np.ndarray
    dimension: int = 1

    def __post_init__(self):
        total = float(self.probability.sum())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"The table holds a Gaussian mass of {total}, not one.")


def ball_radius(d: int, mass: float) -> float:
    return float(math.sqrt(chi2.ppf(mass, d)))


def log_ball_volume(d: int, squared_radius: float) -> float:
    return 0.5 * d * math.log(math.pi * squared_radius) - float(gammaln(1.0 + d / 2.0))


def grid_limit(d: int, mass: float) -> float:
    """Largest energy above its minimum, and half square, kept by the tables."""
    return max(96.0, float(chi2.ppf(mass, d)) + 32.0)


def _log_slices(volume: np.ndarray, half_radius2: np.ndarray, remainder: int) -> float:
    """``log sum_i volume_i Vol{v in R^n : |v|^2 / 2 <= half_radius2_i}``."""
    nu = 0.5 * remainder
    keep = (half_radius2 > 0) & (volume > 0)
    terms = np.log(volume[keep]) + nu * np.log(half_radius2[keep])
    return float(logsumexp(terms)) + nu * LOG_2PI - float(gammaln(nu + 1.0))


def direct(table: Table, d: int, mass: float) -> tuple[float, float, float]:
    """Return ``(log B, log V_star, cutoff)`` for a table and a Gaussian remainder."""
    remainder = d - table.dimension
    if remainder < 0:
        raise ValueError("The table has more coordinates than the potential.")
    half_radius2 = 0.5 * float(chi2.ppf(mass, d))
    if remainder == 0:
        # The regions are unions of cells of the table itself.
        order = np.argsort(table.energy, kind="stable")
        cumulative = np.cumsum(table.probability[order])
        j = int(np.searchsorted(cumulative, mass))
        before = cumulative[j - 1] if j else 0.0
        fraction = (mass - before) / table.probability[order[j]]
        optimum = table.volume[order[:j]].sum() + fraction * table.volume[order[j]]
        ball = table.volume[table.half_square <= half_radius2].sum()
        return math.log(ball), math.log(optimum), float(table.energy[order[j]])
    nu = 0.5 * remainder

    def covered(q: float) -> float:
        return float(
            np.sum(table.probability * gammainc(nu, np.maximum(q - table.energy, 0.0)))
        )

    low = float(table.energy.min())
    cutoff = brentq(
        lambda q: covered(q) - mass, low + 1e-12, low + 80.0 + 2.0 * d, xtol=1e-13
    )
    return (
        _log_slices(table.volume, half_radius2 - table.half_square, remainder),
        _log_slices(table.volume, cutoff - table.energy, remainder),
        float(cutoff),
    )


def _deposit(values: np.ndarray, weights: np.ndarray, mesh: int, n: int) -> np.ndarray:
    """Spread each weight linearly over the two grid points around its value."""
    index = np.floor(values * mesh).astype(np.int64)
    use = (index >= 0) & (index < n - 1)
    j = index[use]
    fraction = values[use] * mesh - j
    w = weights[use]
    return np.bincount(j, w * (1.0 - fraction), n) + np.bincount(j + 1, w * fraction, n)


def _convolve(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    size = next_fast_len(2 * len(p) - 1, real=True)
    return np.maximum(irfft(rfft(p, size) * rfft(q, size), size)[:len(p)], 0.0)


def _power(p: np.ndarray, count: int) -> np.ndarray:
    """Convolution power by repeated squaring, truncated to the grid."""
    result = None
    while count:
        if count & 1:
            result = p if result is None else _convolve(result, p)
        count >>= 1
        if count:
            p = _convolve(p, p)
    return result


def _sum_below(cut: float, mesh: int, weights: np.ndarray) -> float:
    """Sum of grid weights below ``cut``, with the cell of ``cut`` split linearly."""
    position = cut * mesh + 0.5
    j = int(position)
    return float(weights[:j].sum() + (position - j) * weights[j])


def convolved(
    blocks: list[tuple[Table, int]],
    d: int,
    mass: float,
    mesh: int = 1024,
    limit: float | None = None,
) -> tuple[float, float, float]:
    """Return ``(log B, log V_star, cutoff)`` for a sum over independent coordinates.

    ``blocks`` lists one-dimensional tables with their multiplicities. The
    coordinates that they do not cover are Gaussian. The law of ``H`` over the
    tabulated coordinates, counted from its minimum, and the volume measure of
    ``|u|^2 / 2`` tilted by ``exp(-|u|^2 / 2)`` are put on a grid of step
    ``1 / mesh`` and convolved.
    """
    k = sum(count for _, count in blocks)
    remainder = d - k
    if remainder < 0 or any(table.dimension != 1 for table, _ in blocks):
        raise ValueError("The blocks must be one-dimensional and fit in d coordinates.")
    half_radius2 = 0.5 * float(chi2.ppf(mass, d))
    if limit is None:
        limit = grid_limit(d, mass)
    n = int(limit * mesh) + 2
    x = np.arange(n) / mesh
    shift, law, measure = 0.0, None, None
    for table, count in blocks:
        low = float(table.energy.min())
        shift += count * low
        a = _power(_deposit(table.energy - low, table.probability, mesh, n), count)
        b = _power(
            _deposit(
                table.half_square, table.volume * np.exp(-table.half_square), mesh, n
            ), count
        )
        law = a if law is None else _convolve(law, a)
        measure = b if measure is None else _convolve(measure, b)
    if 1.0 - law.sum() > 1e-3 * (1.0 - mass):
        raise ArithmeticError(f"The energy grid lost mass ({law.sum()}); raise limit.")
    if remainder == 0:
        cumulative = np.cumsum(law)
        j = int(np.searchsorted(cumulative, mass))
        q = (j - 0.5 + (mass - cumulative[j - 1]) / law[j]) / mesh
        if max(q, half_radius2) > 0.9 * limit:
            raise ArithmeticError(
                "A cutoff is close to the end of the grid; raise limit."
            )
        log_opt = math.log(
            _sum_below(q, mesh,
                       np.exp(x) * law)
        ) + shift + 0.5 * k * LOG_2PI
        log_ball = math.log(_sum_below(half_radius2, mesh, np.exp(x) * measure))
        return log_ball, log_opt, q + shift
    nu = 0.5 * remainder

    def covered(q: float) -> float:
        return float(np.sum(law * gammainc(nu, np.maximum(q - x, 0.0))))

    q = brentq(lambda t: covered(t) - mass, 1e-12, 0.9 * limit, xtol=1e-13)
    if half_radius2 > 0.9 * limit:
        raise ArithmeticError("The ball is close to the end of the grid; raise limit.")
    log_opt = _log_slices(np.exp(x) * law, q - x, remainder) + shift + 0.5 * k * LOG_2PI
    log_ball = _log_slices(np.exp(x) * measure, half_radius2 - x, remainder)
    return log_ball, log_opt, q + shift


def radial(d: int, a: float, mass: float) -> tuple[float, float, float]:
    """``exp(ell) = exp(-a |z|^2 / 2) + exp(-a d / 2)`` with ``a > 1``.

    ``H`` is a function of ``X = |z|^2 / 2`` with one minimum, so the optimum is
    the spherical shell of Gaussian ranks ``[left, left + mass]`` on which ``H``
    takes equal values at both ends, or the ball when ``left = 0``.
    """
    nu = 0.5 * d

    def energy(x: float) -> float:
        return float(np.logaddexp((1.0 - a) * x, x - a * nu))

    def log_volume(left: float, right: float) -> float:
        x, y = gammaincinv(nu, left), gammaincinv(nu, right)
        inner = gammaincc(nu, a * x) - gammaincc(nu, a * y)
        outer = math.exp(-a * nu + nu * math.log(a) -
                         gammaln(nu + 1.0)) * (y**nu - x**nu)
        return math.log(inner + outer) + nu * math.log(2.0 * math.pi / a)

    def difference(left: float) -> float:
        return energy(gammaincinv(nu, left)) - energy(gammaincinv(nu, left + mass))

    left = 0.0 if difference(0.0) <= 0 else brentq(
        difference, 0.0, 1.0 - mass, xtol=1e-15
    )
    cutoff = energy(gammaincinv(nu, left + mass))
    return log_volume(0.0, mass), log_volume(left, left + mass), cutoff


def shifted_ball(d: int,
                 mass: float,
                 squared_shift: float,
                 constant: float = 0.0) -> tuple[float, float, float]:
    """``ell(z) = constant + delta . z`` with ``|delta|^2 = squared_shift``.

    ``H = |z + delta|^2 / 2 - |delta|^2 / 2 + constant``, so the optimum is the
    ball centred at ``-delta`` of Gaussian mass ``mass``.
    """

    def log_tilted(squared_radius: float) -> float:
        # log int_{|z|^2 <= s} exp(delta . z) dz
        return log_ball_volume(d, squared_radius) + math.log(
            hyp0f1(1.0 + d / 2.0, squared_shift * squared_radius / 4.0)
        )

    central = float(chi2.ppf(mass, d))
    if squared_shift == 0:
        return log_tilted(central) + constant, log_tilted(central) + constant, (
            0.5 * central + constant
        )
    shifted = float(ncx2.ppf(mass, d, squared_shift))
    return (
        log_tilted(central) + constant,
        log_tilted(shifted) - squared_shift + constant,
        0.5 * shifted - 0.5 * squared_shift + constant,
    )
