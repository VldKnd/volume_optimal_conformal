"""Test potentials for Gaussian-preserving rearrangements.

A rearrangement ``S`` of the Gaussian ball never evaluates the frozen transport
``T``. Its loss, the volume of ``T(S(B))`` and the minimum volume depend on
``T`` only through the log Jacobian ``ell = log |det DT|``, that is through

    H(z) = |z|^2 / 2 + ell(z) = -log p(T z) - (d / 2) log(2 pi).

A test case is therefore one scalar function on the latent space, with no
decoder, no inverse and no sampling from the law. Every smooth ``ell`` is the
log Jacobian of the explicit triangular map that keeps the first ``d - 1``
coordinates and sends the last one to ``int_0^{z_d} exp(ell(z_1, ..., s)) ds``.

Groups (see ``icml_2027/Notes/vladimirs_numerical_checks/FlowBenchmark.pdf``,
pages 7 to 11, and ``research/Experiments.pdf`` of the Overleaf project):

A  primary benchmarks of ``research/``   ``exponentials``, ``funnel``
B  its large-gap constructions           ``centre``, ``grid``
C  its controls and stress laws          ``gaussian``, ``lognormal``, ``curved``,
                                         ``linear``, ``mixture``, ``periodic``,
                                         ``seven``

Each potential gives ``log_jacobian`` (``ell``, differentiable to first order),
``__call__`` (``H``), ``log_cost`` (``H`` plus the Gaussian constant, the
``log c`` of ``research/``) and ``reference`` (exact ball and minimum volume).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from predictors.transport.base import BaseTransportPredictor

import reference_volumes as quadrature
from reference_volumes import LOG_2PI, Reference, Table

DOUBLE = torch.float64


def latent_code(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """``Phi^{-1}`` of a distribution function known through both of its tails."""
    tiny = torch.finfo(lower.dtype).tiny
    return torch.where(
        lower <= 0.5,
        torch.special.ndtri(lower.clamp_min(tiny)),
        -torch.special.ndtri(upper.clamp_min(tiny)),
    )


def bisect(code, z: torch.Tensor, left, right, iterations: int = 64) -> torch.Tensor:
    """Solve ``code(y) = z`` for an increasing ``code`` between two brackets."""
    with torch.no_grad():
        for _ in range(iterations):
            middle = 0.5 * (left + right)
            below = code(middle) < z
            left = torch.where(below, middle, left)
            right = torch.where(below, right, middle)
        return 0.5 * (left + right)


def mixture_energy(y, log_weights, means, scales) -> torch.Tensor:
    """``-log`` density of a Gaussian mixture; parameters broadcast on the last axis."""
    v = (y.unsqueeze(-1) - means) / scales
    return 0.5 * LOG_2PI - torch.logsumexp(
        log_weights - torch.log(scales) - 0.5 * v.square(), dim=-1
    )


def mixture_code(y, weights, means, scales) -> torch.Tensor:
    v = (y.unsqueeze(-1) - means) / scales
    return latent_code(
        (weights * torch.special.ndtr(v)).sum(-1),
        (weights * torch.special.ndtr(-v)).sum(-1),
    )


def mixture_quantile(z, weights, means, scales) -> torch.Tensor:
    ends = means + scales * z.unsqueeze(-1)
    return bisect(
        lambda y: mixture_code(y, weights, means, scales), z, ends.amin(-1),
        ends.amax(-1)
    )


class LineLaw:
    """A law on the line and its increasing transport ``t = F^{-1} o Phi``."""

    def energy(self, y: torch.Tensor) -> torch.Tensor:
        """``-log`` density at ``y``, differentiable."""
        raise NotImplementedError

    def code(self, y: torch.Tensor) -> torch.Tensor:
        """``t^{-1}(y) = Phi^{-1}(F(y))``, accurate in both tails."""
        raise NotImplementedError

    def bracket(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def response_grid(self, reach: float) -> np.ndarray:
        """Regular grid of ``y`` on which the code and the energy reach ``reach``."""
        raise NotImplementedError

    def quantile(self, z: torch.Tensor) -> torch.Tensor:
        """``t(z)`` by bisection, without a graph."""
        return bisect(self.code, z, *self.bracket(z))

    def transport(self, z: torch.Tensor) -> torch.Tensor:
        """``t(z)`` with its exact first derivative ``phi(z) / f(t(z))``.

        The bisection carries no gradient, so the solution is extended linearly
        around its detached value.
        """
        base = z.detach()
        y = self.quantile(base)
        slope = torch.exp(self.energy(y) - 0.5 * base.square() - 0.5 * LOG_2PI)
        return y + (z - base) * slope

    def log_derivative(self, z: torch.Tensor) -> torch.Tensor:
        """``log t'(z)``, with exact first derivatives in ``z``."""
        z64 = z.to(DOUBLE)
        value = self.energy(self.transport(z64)) - 0.5 * z64.square() - 0.5 * LOG_2PI
        return value.to(z.dtype)

    def table(self, reach: float) -> Table:
        """Tabulate the coordinate on its response grid, for the references."""
        y = torch.from_numpy(self.response_grid(reach))
        step = float(y[1] - y[0])
        with torch.no_grad():
            energy = self.energy(y)
            code = self.code(y)
        return Table(
            energy=(energy - 0.5 * LOG_2PI).numpy(),
            half_square=(0.5 * code.square()).numpy(),
            probability=(torch.exp(-energy) * step).numpy(),
            volume=np.full(len(y), step),
        )


class NoisyExponentialLaw(LineLaw):
    """``Exp(1) + sigma N(0, 1)``, as in ``research/python/gains/references.py``."""

    def __init__(self, sigma: float):
        if sigma <= 0:
            raise ValueError("The noise scale must be positive.")
        self.sigma = float(sigma)

    def energy(self, y):
        s = self.sigma
        return y - 0.5 * s * s - torch.special.log_ndtr(y / s - s)

    def code(self, y):
        s = self.sigma
        g = torch.exp(-self.energy(y))
        return latent_code(
            torch.special.ndtr(y / s) - g,
            torch.special.ndtr(-y / s) + g
        )

    def bracket(self, z):
        s = self.sigma
        return s * z, 2.0 * z.square() + 20.0 + 4.0 * s * z.abs()

    def response_grid(self, reach):
        step = 1.0 / 4096.0
        count = int((reach + 19.0 + 18.0 * self.sigma) / step)
        return (np.arange(count) + 0.5) * step - 18.0 * self.sigma


class GaussianMixtureLaw(LineLaw):
    """A finite Gaussian mixture on the line."""

    def __init__(self, weights, means, scales):
        self.weights = torch.as_tensor(weights, dtype=DOUBLE)
        self.means = torch.as_tensor(means, dtype=DOUBLE)
        self.scales = torch.as_tensor(scales, dtype=DOUBLE)
        if abs(float(self.weights.sum()) - 1.0) > 1e-12:
            raise ValueError("The mixture weights must sum to one.")

    def energy(self, y):
        return mixture_energy(y, torch.log(self.weights), self.means, self.scales)

    def code(self, y):
        return mixture_code(y, self.weights, self.means, self.scales)

    def bracket(self, z):
        ends = self.means + self.scales * z.unsqueeze(-1)
        return ends.amin(-1), ends.amax(-1)

    def response_grid(self, reach):
        # A component reaches the energy and the code ``reach`` within
        # sqrt(2 reach) of its standard deviations.
        span = math.sqrt(2.0 * reach) + 1.0
        low = float((self.means - span * self.scales).min())
        high = float((self.means + span * self.scales).max())
        step = float(self.scales.min()) / 1024.0
        return np.arange(low, high, step) + 0.5 * step


def function_table(log_jacobian, reach: float, step: float = 1.0 / 4096.0) -> Table:
    """Tabulate ``ell(u)`` for one latent coordinate ``u`` on a regular grid."""
    half_width = math.sqrt(2.0 * reach) + 1.0
    u = np.arange(-half_width, half_width, step) + 0.5 * step
    ell = log_jacobian(torch.from_numpy(u)).numpy()
    return Table(
        energy=0.5 * u * u + ell,
        half_square=0.5 * u * u,
        probability=np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi) * step,
        volume=np.exp(ell) * step,
    )


class Potential:
    """A test function ``ell`` on ``R^d``, with ``H = |z|^2 / 2 + ell``."""

    name = "potential"
    group = ""
    minima = "1"

    def __init__(self, d: int):
        if d < 2:
            raise ValueError("The potentials need a dimension of at least 2.")
        self.d = int(d)
        self._references: dict[float, Reference] = {}

    @property
    def parameters(self) -> dict[str, float]:
        return {}

    @property
    def label(self) -> str:
        """Name and parameters, in the form accepted by ``make_potential``."""
        if not self.parameters:
            return self.name
        values = ",".join(f"{key}={value:g}" for key, value in self.parameters.items())
        return f"{self.name}:{values}"

    def log_jacobian(self, z: torch.Tensor) -> torch.Tensor:
        """``ell(z)`` of shape ``(n,)``, differentiable to first order in ``z``."""
        raise NotImplementedError

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        """``H(z) = |z|^2 / 2 + ell(z)``."""
        return 0.5 * z.square().sum(-1) + self.log_jacobian(z)

    def log_cost(self, z: torch.Tensor) -> torch.Tensor:
        """``-log p(T z)``, the ``log c`` of ``research/``."""
        return self(z) + 0.5 * self.d * LOG_2PI

    def log_cost_numpy(self, z: np.ndarray) -> np.ndarray:
        """The same on NumPy arrays, the energy expected by the ``research/`` code."""
        with torch.no_grad():
            return self.log_cost(torch.as_tensor(z, dtype=DOUBLE)).numpy()

    def _volumes(self, mass: float) -> tuple[float, float, float, str]:
        """Return ``(log B, log V_star, cutoff, method)``."""
        raise NotImplementedError

    def reference(self, mass: float = 0.95) -> Reference:
        """Exact volume of the ball image and minimum volume at this mass."""
        if mass not in self._references:
            log_ball, log_opt, cutoff, method = self._volumes(mass)
            self._references[mass] = Reference(
                self.label, self.d, mass, log_ball, log_opt, cutoff, method
            )
        return self._references[mass]


# ----------------------------------------------------------------- group A


class NoisyExponentials(Potential):
    """Every coordinate is ``Exp(1) + sigma N(0, 1)`` under its quantile map.

    ``ell(z) = sum_j log t'(z_j)``. Each coordinate is an exponential plus
    Gaussian noise, the law of the exponential example (``skew`` in
    ``research/python/gains``). The mode moves away from the origin like
    ``sqrt(d)``.
    """

    name = "exponentials"
    group = "A"

    def __init__(self, d: int, sigma: float = 0.5):
        super().__init__(d)
        self.law = NoisyExponentialLaw(sigma)

    @property
    def parameters(self):
        return {"sigma": self.law.sigma}

    def log_jacobian(self, z):
        return self.law.log_derivative(z).sum(-1)

    def _volumes(self, mass):
        table = self.law.table(quadrature.grid_limit(self.d, mass))
        return *quadrature.convolved([(table, self.d)], self.d, mass), "convolution"


class BoundedFunnel(Potential):
    """``ell(z) = (d - 1) b tanh(z_1)``: one coordinate sets the scale of the others.

    The law of ``research/`` multiplies ``z_2, ..., z_d`` by ``exp(b tanh z_1)``.
    """

    name = "funnel"
    group = "A"

    def __init__(self, d: int, b: float = 0.2):
        super().__init__(d)
        self.b = float(b)

    @property
    def parameters(self):
        return {"b": self.b}

    def log_jacobian(self, z):
        return (self.d - 1) * self.b * torch.tanh(z[..., 0])

    def _volumes(self, mass):
        height = (self.d - 1) * self.b
        table = function_table(
            lambda u: height * torch.tanh(u), quadrature.grid_limit(self.d, mass)
        )
        return *quadrature.direct(table, self.d, mass), "quadrature in z_1"


# ----------------------------------------------------------------- group B


class CostlyCentre(Potential):
    """``exp(ell) = exp(-a |z|^2 / 2) + exp(-a d / 2)`` with ``a > 1``.

    ``H`` depends on ``|z|`` alone and is minimal on a sphere, so the optimum
    is a spherical shell that leaves the centre out (``Radial`` in
    ``research/python/gaps.py``).
    """

    name = "centre"
    group = "B"
    minima = "sphere"

    def __init__(self, d: int, a: float = 3.0):
        super().__init__(d)
        if a <= 1:
            raise ValueError("The radial potential needs a > 1.")
        self.a = float(a)

    @property
    def parameters(self):
        return {"a": self.a}

    def log_jacobian(self, z):
        half = 0.5 * z.square().sum(-1)
        return torch.logaddexp(
            -self.a * half, torch.full_like(half, -0.5 * self.a * self.d)
        )

    def _volumes(self, mass):
        return *quadrature.radial(self.d, self.a, mass), "incomplete gamma functions"


class MixtureGrid(Potential):
    """The first ``p`` coordinates are three-component mixtures, the others Gaussian.

    The mixture is ``.2 N(-L, .6^2) + .5 N(0, 1.5^2) + .3 N(1.3 L, .9^2)`` under
    its quantile map (``Mixture`` in ``research/python/gaps.py``). ``H`` has
    ``3^p`` minima of equal height, separated by walls that grow like ``L^2``.
    """

    name = "grid"
    group = "B"
    WEIGHTS = (0.2, 0.5, 0.3)
    SCALES = (0.6, 1.5, 0.9)

    def __init__(self, d: int, p: int = 2, L: float = 8.0):
        super().__init__(d)
        p = int(p)
        if not 1 <= p <= d:
            raise ValueError("The number of mixture coordinates must lie in [1, d].")
        self.p, self.L = p, float(L)
        self.minima = f"3^{p}"
        self.law = GaussianMixtureLaw(
            self.WEIGHTS, (-self.L, 0.0, 1.3 * self.L), self.SCALES
        )

    @property
    def parameters(self):
        return {"p": self.p, "L": self.L}

    def log_jacobian(self, z):
        return self.law.log_derivative(z[..., :self.p]).sum(-1)

    def _volumes(self, mass):
        table = self.law.table(quadrature.grid_limit(self.d, mass))
        if self.p == 1:
            return *quadrature.direct(table, self.d, mass), "quadrature in y_1"
        return *quadrature.convolved([(table, self.p)], self.d, mass), "convolution"


# ----------------------------------------------------------------- group C


class GaussianNull(Potential):
    """``ell = 0``: the ball is optimal."""

    name = "gaussian"
    group = "C"

    def log_jacobian(self, z):
        return 0.0 * z.sum(-1)

    def _volumes(self, mass):
        return *quadrature.shifted_ball(self.d, mass, 0.0), "closed form"


class Lognormal(Potential):
    """``ell(z) = d log a + a sum_j z_j`` with ``a = sqrt(2 / d)``.

    Every coordinate is ``exp(a z_j)``. The optimum is the ball centred at
    ``-a 1``, at distance ``sqrt 2`` from the origin in every dimension.
    """

    name = "lognormal"
    group = "C"

    def __init__(self, d: int):
        super().__init__(d)
        self.a = math.sqrt(2.0 / d)

    def log_jacobian(self, z):
        return self.d * math.log(self.a) + self.a * z.sum(-1)

    def coordinate_table(self, mass: float) -> Table:
        return function_table(
            lambda u: math.log(self.a) + self.a * u,
            quadrature.grid_limit(self.d, mass)
        )

    def _volumes(self, mass):
        constant = self.d * math.log(self.a)
        return *quadrature.shifted_ball(self.d, mass, 2.0, constant), "closed form"


class PairedScale(Potential):
    """``ell(z) = sum_j g(x_j)`` over the pairs ``(x_j, t_j) = (z_{2j-1}, z_{2j})``.

    The laws of ``research/`` send a pair to ``(x, exp(g(x)) t + .6 (x^2 - 1))``.
    The shear changes the law and not ``ell``. An unpaired last coordinate is
    left unchanged.
    """

    def __init__(self, d: int):
        super().__init__(d)
        self.pairs = d // 2

    def log_scale(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def log_jacobian(self, z):
        return self.log_scale(z[..., 0:2 * self.pairs:2]).sum(-1)

    def coordinate_table(self, mass: float) -> Table:
        return function_table(self.log_scale, quadrature.grid_limit(self.d, mass))

    def _volumes(self, mass):
        table = self.coordinate_table(mass)
        if self.pairs == 1:
            return *quadrature.direct(table, self.d, mass), "quadrature in x_1"
        blocks = [(table, self.pairs)]
        return *quadrature.convolved(blocks, self.d, mass), "convolution"


class CurvedPairs(PairedScale):
    """``g(x) = b tanh(x)``, ``b = 0.9 / sqrt(d // 2)`` (``bend`` in ``research/``)."""

    name = "curved"
    group = "C"

    def __init__(self, d: int):
        super().__init__(d)
        self.b = 0.9 / math.sqrt(self.pairs)

    def log_scale(self, x):
        return self.b * torch.tanh(x)


class Linear(PairedScale):
    """``g(x) = 0.7 x``: the optimum is a ball shifted by ``0.7`` on every ``x_j``."""

    name = "linear"
    group = "C"
    slope = 0.7

    def __init__(self, d: int):
        if d % 2:
            raise ValueError(
                "The linear and periodic potentials need an even dimension."
            )
        super().__init__(d)

    def log_scale(self, x):
        return self.slope * x

    def _volumes(self, mass):
        shift = self.slope**2 * self.pairs
        return *quadrature.shifted_ball(self.d, mass, shift), "closed form"


class Periodic(PairedScale):
    """``g(x) = cos(2.5 x)``: two minima for each pair, ``2^(d/2)`` in all."""

    name = "periodic"
    group = "C"
    frequency = 2.5

    def __init__(self, d: int):
        if d % 2:
            raise ValueError(
                "The linear and periodic potentials need an even dimension."
            )
        super().__init__(d)
        self.minima = f"2^{self.pairs}"

    def log_scale(self, x):
        return torch.cos(self.frequency * x)


class TwoModeMixture(Potential):
    """The first coordinate is ``.25 N(-s, 1) + .75 N(s, 1)`` under its quantile map.

    ``research/`` uses ``s = 2.5``. ``H`` has two minima for ``s > 1.42``.
    """

    name = "mixture"
    group = "C"
    minima = "2"

    def __init__(self, d: int, s: float = 2.5):
        super().__init__(d)
        self.s = float(s)
        self.law = GaussianMixtureLaw((0.25, 0.75), (-self.s, self.s), (1.0, 1.0))

    @property
    def parameters(self):
        return {"s": self.s}

    def log_jacobian(self, z):
        return self.law.log_derivative(z[..., 0])

    def _volumes(self, mass):
        table = self.law.table(quadrature.grid_limit(self.d, mass))
        return *quadrature.direct(table, self.d, mass), "quadrature in y_1"


class SevenComponents(Potential):
    """A seven-component Gaussian mixture in two coordinates of a rotated basis.

    ``ell(z) = ell_7((Q z)_1, (Q z)_2)`` with ``Q`` the orthonormal cosine basis
    and ``ell_7`` the log Jacobian of the triangular map onto the mixture
    (``research/python/seven.py``). Two components share a mode, so ``H`` has
    six minima.
    """

    name = "seven"
    group = "C"
    minima = "6"
    # Weight, two means, two marginal standard deviations, correlation.
    COMPONENTS = (
        (0.21, -4.7, -1.8, 0.40, 0.64, 0.25),
        (0.04, -3.1, 2.4, 1.35, 1.15, -0.45),
        (0.16, -1.6, -0.7, 0.78, 0.53, 0.62),
        (0.12, -0.3, 1.8, 1.16, 0.64, -0.20),
        (0.23, 1.2, -2.5, 0.58, 0.40, 0.42),
        (0.09, 3.4, 1.9, 0.65, 1.22, -0.55),
        (0.15, 5.4, -0.4, 0.72, 0.44, 0.10),
    )

    def __init__(self, d: int):
        super().__init__(d)
        columns = torch.tensor(self.COMPONENTS, dtype=DOUBLE).T
        self.weights, self.m1, self.m2, self.s1, self.s2, self.rho = columns
        self.conditional_scale = self.s2 * torch.sqrt(1.0 - self.rho.square())
        self.first = GaussianMixtureLaw(self.weights, self.m1, self.s1)
        index = torch.arange(d, dtype=DOUBLE)
        self.basis = torch.stack(
            (
                torch.full((d, ), 1.0 / math.sqrt(d), dtype=DOUBLE),
                math.sqrt(2.0 / d) *
                torch.cos(math.pi * (2.0 * index + 1.0) / (2.0 * d)),
            )
        )

    def _conditional(self, y0: torch.Tensor):
        """Posterior weights and conditional means of the second coordinate."""
        centred = (y0.unsqueeze(-1) - self.m1) / self.s1
        logits = torch.log(self.weights / self.s1) - 0.5 * centred.square()
        return torch.softmax(logits, dim=-1), self.m2 + self.rho * self.s2 * centred

    def joint_energy(self, y0: torch.Tensor, y1: torch.Tensor) -> torch.Tensor:
        """``-log`` of the bivariate mixture density."""
        centred = (y0.unsqueeze(-1) - self.m1) / self.s1
        means = self.m2 + self.rho * self.s2 * centred
        u = (y1.unsqueeze(-1) - means) / self.conditional_scale
        return LOG_2PI - torch.logsumexp(
            torch.log(self.weights / (self.s1 * self.conditional_scale)) - 0.5 *
            (centred.square() + u.square()),
            dim=-1,
        )

    def planar_log_jacobian(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """``ell_7`` at two latent coordinates, with exact first derivatives."""
        y0 = self.first.transport(x0)
        weights, means = self._conditional(y0)
        scale = self.conditional_scale
        base = mixture_quantile(x1.detach(), weights.detach(), means.detach(), scale)
        # One implicit step: F(y1 | y0) = Phi(x1) fixes the derivatives of y1.
        lower = (weights *
                 torch.special.ndtr((base.unsqueeze(-1) - means) / scale)).sum(-1)
        density = torch.exp(
            -mixture_energy(base, torch.log(weights.detach()), means.detach(), scale)
        ).clamp_min(1e-250)
        step = -(lower - torch.special.ndtr(x1)) / density
        y1 = base + (step - step.detach())
        return self.joint_energy(y0, y1) - 0.5 * (x0.square() + x1.square()) - LOG_2PI

    def log_jacobian(self, z):
        x = z.to(DOUBLE) @ self.basis.T
        return self.planar_log_jacobian(x[..., 0], x[..., 1]).to(z.dtype)

    def planar_table(self, mass: float, cells: int = 3_000_000) -> Table:
        """Tabulate the two active coordinates on a grid of the response plane."""
        span = quadrature.ball_radius(self.d, mass) + 4.0
        low0 = float((self.m1 - span * self.s1).min())
        high0 = float((self.m1 + span * self.s1).max())
        low1 = float((self.m2 - span * self.s2).min())
        high1 = float((self.m2 + span * self.s2).max())
        step = math.sqrt((high0 - low0) * (high1 - low1) / cells)
        y0 = torch.arange(low0, high0, step, dtype=DOUBLE) + 0.5 * step
        y1 = torch.arange(low1, high1, step, dtype=DOUBLE) + 0.5 * step
        energy, half_square = [], []
        with torch.no_grad():
            code0 = self.first.code(y0)
            for value, code in zip(y0, code0):
                first = value.expand(len(y1))
                weights, means = self._conditional(first)
                code1 = mixture_code(y1, weights, means, self.conditional_scale)
                energy.append(self.joint_energy(first, y1))
                half_square.append(0.5 * (code.square() + code1.square()))
        energy = torch.cat(energy).numpy()
        return Table(
            energy=energy - LOG_2PI,
            half_square=torch.cat(half_square).numpy(),
            probability=np.exp(-energy) * step * step,
            volume=np.full(len(energy), step * step),
            dimension=2,
        )

    def _volumes(self, mass):
        table = self.planar_table(mass)
        return *quadrature.direct(table, self.d, mass), "quadrature in two coordinates"


# ----------------------------------------------------------------- registry

POTENTIALS: dict[str, type[Potential]] = {
    cls.name: cls
    for cls in (
        NoisyExponentials,
        BoundedFunnel,
        CostlyCentre,
        MixtureGrid,
        GaussianNull,
        Lognormal,
        CurvedPairs,
        Linear,
        TwoModeMixture,
        Periodic,
        SevenComponents,
    )
}

# The cases of research/ with the dimensions of its tables.
SUITES: dict[str, tuple[tuple[str, tuple[int, ...]], ...]] = {
    "A": (
        ("exponentials:sigma=0.5", (16, 32, 64)),
        ("exponentials:sigma=0.25", (16, 32, 64)),
        ("funnel:b=0.2", (16, 32, 64)),
    ),
    "B": (
        ("centre:a=3", (8, 16)),
        ("centre:a=2.5", (32, 64)),
        ("centre:a=2.25", (64, )),
        ("centre:a=2", (64, )),
        ("grid:p=2,L=8", (2, )),
        ("grid:p=2,L=32", (2, )),
        ("grid:p=4,L=16", (8, 32, 64)),
        ("grid:p=4,L=32", (8, 64)),
        ("grid:p=4,L=8", (64, )),
    ),
    "C": (
        ("gaussian", (2, 4, 8, 16, 32, 64)),
        ("lognormal", (2, 4, 8, 16, 32, 64)),
        ("curved", (2, 4, 8, 16, 32, 64)),
        ("linear", (2, 4, 8, 16, 32, 64)),
        ("mixture:s=2.5", (2, 4, 8, 16, 32, 64)),
        ("periodic", (2, 4, 8, 16, 32, 64)),
        ("seven", (32, 128)),
    ),
}


def make_potential(spec: str, d: int) -> Potential:
    """Build a potential from ``name`` or ``name:key=value,key=value``."""
    name, _, tail = spec.partition(":")
    if name not in POTENTIALS:
        raise ValueError(
            f"Unknown potential {name!r}. Choose one of {sorted(POTENTIALS)}."
        )
    arguments = {}
    for item in filter(None, tail.split(",")):
        key, _, value = item.partition("=")
        arguments[key.strip()] = float(value)
    return POTENTIALS[name](d, **arguments)


class PotentialTransport(torch.nn.Module, BaseTransportPredictor):
    """A potential behind the interface of the trained transports.

    The rearrangement trainer only asks a transport for its log Jacobian, so
    only ``log_det`` is defined. The conditioning variable is a dummy of
    dimension one, kept so that the conditional pipeline applies unchanged.
    """

    def __init__(self, potential: Potential):
        super().__init__()
        self.potential = potential
        self.x_dim, self.y_dim = 1, potential.d

    def log_det(self, x: torch.Tensor, u: torch.Tensor, **_unused) -> torch.Tensor:
        del x
        return self.potential.log_jacobian(u)

    def pushforward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "A test potential has no decoder, only a log Jacobian."
        )

    def pullback(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "A test potential has no decoder, only a log Jacobian."
        )
