"""Fixed exact transports of the ``research/`` benchmark, as transport predictors.

Each law is a closed-form invertible decoder ``T`` from ``N(0, I_d)`` to a
response law, so no base model is fitted and any excess volume is the fault of
the rearrangement alone. The definitions follow ``research/python/targets.py``
and ``research/python/stress_flow.py`` of the Overleaf repository:

``gaussian``   identity, the original ball is optimal (null control);
``lognormal``  ``T_j(z) = exp(a z_j)`` with ``a = sqrt(2 / d)``;
``bend``       curved pairs ``(x, t) -> (x, exp(b tanh x) t + 0.6 (x^2 - 1))``
               with ``b = 0.9 / sqrt(d // 2)`` ("curved law");
``mixture``    first coordinate sent to ``0.25 N(-2.5, 1) + 0.75 N(2.5, 1)``,
               the others unchanged ("two modes");
``linear``     curved pairs with log scale ``g(x) = 0.7 x`` (stress law);
``periodic``   curved pairs with log scale ``g(x) = cos(2.5 x)`` (stress law).

All maps act on tensors of shape ``(n, d)`` and are differentiable to first
order in ``z``, which is all the rearrangement loss needs.
"""

from __future__ import annotations

import math
from typing import Callable

import torch

from predictors.transport.base import BaseTransportPredictor

LAW_NAMES = ("gaussian", "lognormal", "bend", "mixture", "linear", "periodic")

LOG_2PI = math.log(2.0 * math.pi)
MIXTURE_SHIFT = 2.5
MIXTURE_WEIGHTS = (0.25, 0.75)
SHEAR = 0.6


class Law:
    """A fixed decoder ``T`` with inverse and log Jacobian determinant."""

    name: str = "law"

    def __init__(self, d: int):
        if d < 2:
            raise ValueError("The benchmark laws need a dimension of at least 2.")
        self.d = d

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode(self, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def log_det(self, z: torch.Tensor) -> torch.Tensor:
        """Return ``log |det DT(z)|`` of shape ``(n,)``."""
        raise NotImplementedError

    def log_cost(self, z: torch.Tensor) -> torch.Tensor:
        """``-log q(T z)``, the log volume cost of the reference benchmark."""
        return 0.5 * (self.d * LOG_2PI + z.square().sum(-1)) + self.log_det(z)


class GaussianLaw(Law):
    name = "gaussian"

    def decode(self, z):
        return z

    def encode(self, y):
        return y

    def log_det(self, z):
        # Zero, but still attached to the graph of z.
        return 0.0 * z.sum(-1)


class LognormalLaw(Law):
    name = "lognormal"

    def __init__(self, d: int):
        super().__init__(d)
        self.a = math.sqrt(2.0 / d)

    def decode(self, z):
        return torch.exp(self.a * z)

    def encode(self, y):
        if bool((y <= 0).any()):
            raise ValueError("Lognormal observations must be positive.")
        return torch.log(y) / self.a

    def log_det(self, z):
        return self.d * math.log(self.a) + self.a * z.sum(-1)


class CurvedPairsLaw(Law):
    """Consecutive pairs ``(x, t) -> (x, exp(g(x)) t + 0.6 (x^2 - 1))``.

    The shear bends the contours at no volume cost and the scale ``exp(g)``
    carries the whole log Jacobian ``sum_j g(x_j)``. An unpaired last
    coordinate, in odd dimension, is left unchanged.
    """

    def __init__(self, d: int, log_scale: Callable[[torch.Tensor], torch.Tensor]):
        super().__init__(d)
        self.log_scale = log_scale
        self.pairs = d // 2

    def _split(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return v[..., 0:2 * self.pairs:2], v[..., 1:2 * self.pairs:2]

    def _merge(self, v: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        columns = list(v.unbind(-1))
        for j, column in enumerate(second.unbind(-1)):
            columns[2 * j + 1] = column
        return torch.stack(columns, dim=-1)

    def decode(self, z):
        x, t = self._split(z)
        return self._merge(z, torch.exp(self.log_scale(x)) * t + SHEAR * (x * x - 1.0))

    def encode(self, y):
        x, s = self._split(y)
        return self._merge(
            y,
            torch.exp(-self.log_scale(x)) * (s - SHEAR * (x * x - 1.0))
        )

    def log_det(self, z):
        x, _ = self._split(z)
        return self.log_scale(x).sum(-1)


class BendLaw(CurvedPairsLaw):
    name = "bend"

    def __init__(self, d: int):
        self.b = 0.9 / math.sqrt(d // 2)
        super().__init__(d, lambda x: self.b * torch.tanh(x))


class LinearLaw(CurvedPairsLaw):
    name = "linear"
    slope = 0.7

    def __init__(self, d: int):
        if d % 2:
            raise ValueError("The stress laws need an even dimension.")
        super().__init__(d, lambda x: self.slope * x)


class PeriodicLaw(CurvedPairsLaw):
    name = "periodic"
    frequency = 2.5

    def __init__(self, d: int):
        if d % 2:
            raise ValueError("The stress laws need an even dimension.")
        super().__init__(d, lambda x: torch.cos(self.frequency * x))


def _ndtr(x: torch.Tensor) -> torch.Tensor:
    return torch.special.ndtr(x)


def mixture_cdf(x: torch.Tensor) -> torch.Tensor:
    low, high = MIXTURE_WEIGHTS
    return low * _ndtr(x + MIXTURE_SHIFT) + high * _ndtr(x - MIXTURE_SHIFT)


def mixture_sf(x: torch.Tensor) -> torch.Tensor:
    low, high = MIXTURE_WEIGHTS
    return low * _ndtr(-x - MIXTURE_SHIFT) + high * _ndtr(MIXTURE_SHIFT - x)


def mixture_energy(x: torch.Tensor) -> torch.Tensor:
    """``-log f_1(x) - log sqrt(2 pi)`` for the first-coordinate mixture."""
    low, high = MIXTURE_WEIGHTS
    return -torch.logaddexp(
        math.log(low) - 0.5 * (x + MIXTURE_SHIFT)**2,
        math.log(high) - 0.5 * (x - MIXTURE_SHIFT)**2,
    )


def mixture_quantile(z: torch.Tensor, iterations: int = 60) -> torch.Tensor:
    """``F_1^{-1}(Phi(z))`` by bisection in the smaller tail (no gradient)."""
    with torch.no_grad():
        t = z.detach().to(torch.float64)
        left, right = t - MIXTURE_SHIFT, t + MIXTURE_SHIFT
        tail = _ndtr(-t.abs())
        for _ in range(iterations):
            middle = 0.5 * (left + right)
            below = torch.where(
                t <= 0,
                mixture_cdf(middle) < tail,
                mixture_sf(middle) > tail
            )
            left = torch.where(below, middle, left)
            right = torch.where(below, right, middle)
        return (0.5 * (left + right)).to(z.dtype)


class MixtureLaw(Law):
    """Two modes along the first coordinate, an exact coordinatewise transport."""

    name = "mixture"

    def _first(self, t: torch.Tensor) -> torch.Tensor:
        # Implicit differentiation of F_1(x) = Phi(t): dx/dt = phi(t) / f_1(x).
        # The bisection carries no gradient, so extend it linearly around the
        # detached solution. First derivatives in t are then exact.
        x0 = mixture_quantile(t)
        slope = torch.exp(mixture_energy(x0) - 0.5 * t.detach()**2)
        return x0 + (t - t.detach()) * slope

    def decode(self, z):
        columns = list(z.unbind(-1))
        columns[0] = self._first(columns[0])
        return torch.stack(columns, dim=-1)

    def encode(self, y):
        columns = list(y.unbind(-1))
        x = columns[0].to(torch.float64)
        lower = mixture_cdf(x)
        code = torch.where(
            lower <= 0.5,
            torch.special.ndtri(lower.clamp_min(torch.finfo(torch.float64).tiny)),
            -torch.special.ndtri(
                mixture_sf(x).clamp_min(torch.finfo(torch.float64).tiny)
            ),
        )
        columns[0] = code.to(y.dtype)
        return torch.stack(columns, dim=-1)

    def log_det(self, z):
        t = z[..., 0]
        return mixture_energy(self._first(t)) - 0.5 * t * t


_LAWS = {
    "gaussian": GaussianLaw,
    "lognormal": LognormalLaw,
    "bend": BendLaw,
    "mixture": MixtureLaw,
    "linear": LinearLaw,
    "periodic": PeriodicLaw,
}


def make_law(name: str, d: int) -> Law:
    if name not in _LAWS:
        raise ValueError(f"Unknown law {name!r}. Choose one of {LAW_NAMES}.")
    return _LAWS[name](d)


class FixedTransport(torch.nn.Module, BaseTransportPredictor):
    """A closed-form law behind the interface of the trained transports.

    The conditioning variable is a dummy of dimension one, kept only so that
    the conditional rearrangement pipeline applies unchanged.
    """

    def __init__(self, law: Law):
        super().__init__()
        self.law = law
        self.x_dim, self.y_dim = 1, law.d

    def pushforward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        del x
        return self.law.decode(u)

    def pullback(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        del x
        return self.law.encode(y)

    def log_det(self, x: torch.Tensor, u: torch.Tensor, **_unused) -> torch.Tensor:
        del x
        return self.law.log_det(u)
