"""Fixed transports of the cross-family benchmark of ``research/python/transfer``.

Each law is an exact invertible decoder ``T`` from ``N(0, I_d)`` to a response
law. Nothing is fitted: a response is ``y = T(z)`` for a Gaussian ``z``, and the
minimum volume at every level is known. The definitions follow
``research/python/transfer/suite.py`` of the Overleaf repository:

``dense``     three affine couplings, each in its own random orthogonal basis,
              so every coordinate interacts nonlinearly with the others;
``clusters``  four unequal groups. One rotated direction is sent to a Gaussian
              mixture ``x``; the other coordinates are shifted and rescaled by
              amounts that depend on ``x``, then everything is rotated again;
``rings``     radial scaling ``T(z) = exp(g(|z|^2 / d)) z`` whose cheapest
              region is an annulus;
``tail``      first coordinate sent to ``z_1 exp(0.21 z_1^2)``, a polynomial
              tail;
``shear``     pairs ``(x, t) -> (x, t + x^2 - 1)``. The Jacobian is one, so the
              ball is optimal (null control).

The rotations and cluster parameters of ``dense`` and ``clusters`` are the
frozen ones of that repository (``transports.npz``, decoder seed 421). They
exist in dimensions 8, 16, 32 and 64 only. The other three laws have no
parameters.

All maps act on ``float64`` tensors of shape ``(n, d)``. ``decode``, ``log_det``
and ``log_cost`` are differentiable to first order in ``z``, which is all the
rearrangement loss needs. ``encode`` is meant for evaluation.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from predictors.transport.base import BaseTransportPredictor

LAW_NAMES = ("dense", "clusters", "rings", "tail", "shear")
DIMENSIONS = (8, 16, 32, 64)
PARAMETERS_FILE = Path(__file__).resolve().parent / "transports.npz"

DOUBLE = torch.float64
LOG_2PI = math.log(2.0 * math.pi)

RINGS_AMPLITUDE = 0.95
TAIL_RATE = 0.21
CLUSTER_WEIGHTS = (0.46, 0.09, 0.30, 0.15)
CLUSTER_MEANS = (-6.0, -1.6, 2.8, 7.0)
CLUSTER_SCALES = (0.93, 0.69, 0.79, 1.05)


@lru_cache(maxsize=None)
def frozen_parameters(d: int) -> dict[str, torch.Tensor]:
    """Arrays of ``transports.npz`` for one dimension, without the ``_d`` suffix."""
    if d not in DIMENSIONS:
        raise ValueError(
            f"The frozen parameters exist in dimensions {DIMENSIONS}, not {d}."
        )
    suffix = f"_{d}"
    with np.load(PARAMETERS_FILE, allow_pickle=False) as archive:
        return {
            key[:-len(suffix)]: torch.from_numpy(archive[key]).to(DOUBLE)
            for key in archive.files if key.endswith(suffix)
        }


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
        """``-log q(T z)``, the ``torch_log_cost`` of the reference benchmark."""
        return 0.5 * (self.d * LOG_2PI + z.square().sum(-1)) + self.log_det(z)

    def sample(self, n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw ``n`` latent points ``z ~ N(0, I_d)`` and their responses ``T(z)``."""
        generator = torch.Generator().manual_seed(seed)
        z = torch.randn(n, self.d, generator=generator, dtype=DOUBLE)
        with torch.no_grad():
            return z, self.decode(z)


class DenseLaw(Law):
    """Three affine couplings in three frozen orthogonal bases.

    A layer rotates the point, keeps the first half ``u`` and sends the second
    half ``v`` to ``exp(scale(u)) v + shift(u)``. The log scales sum to the
    ``common`` term, which is the log Jacobian of the layer and lies in
    ``[-1.75, 1.75]``.
    """

    name = "dense"

    def __init__(self, d: int):
        super().__init__(d)
        self.mixers = frozen_parameters(d)["mixers"]
        self.half = d // 2

    @staticmethod
    def _coupling(u: torch.Tensor):
        common = 1.75 * torch.tanh(
            1.05 * u[..., 0] + 0.8 * torch.sin(1.3 * u[..., 1]) +
            0.55 * u[..., 2] * u[..., 3]
        )
        local = torch.tanh(u)
        scale = common[..., None] / u.shape[-1] + 0.38 * (
            local - local.mean(-1, keepdim=True)
        )
        return scale, 0.4 * torch.sin(u), common

    def _forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, total = z, 0.0
        for mixer in self.mixers.to(z):
            x = x @ mixer
            u, v = x[..., :self.half], x[..., self.half:]
            scale, shift, common = self._coupling(u)
            x = torch.cat((u, torch.exp(scale) * v + shift), dim=-1)
            total = total + common
        return x, total

    def decode(self, z):
        return self._forward(z)[0]

    def encode(self, y):
        x = y
        for mixer in reversed(self.mixers.to(y)):
            u, v = x[..., :self.half], x[..., self.half:]
            scale, shift, _ = self._coupling(u)
            x = torch.cat((u, (v - shift) * torch.exp(-scale)), dim=-1) @ mixer.T
        return x

    def log_det(self, z):
        return self._forward(z)[1]


def normal_cdf(x: torch.Tensor) -> torch.Tensor:
    """``Phi(x)`` through ``erfc``, which keeps full relative accuracy in the tails.

    ``torch.special.ndtr`` is ``(1 + erf) / 2`` in some releases and then loses
    the lower tail: at ``x = -8`` its relative error is about 2%.
    """
    return 0.5 * torch.erfc(-x * math.sqrt(0.5))


def _cluster_parameters(like: torch.Tensor):
    return (
        like.new_tensor(CLUSTER_WEIGHTS), like.new_tensor(CLUSTER_MEANS),
        like.new_tensor(CLUSTER_SCALES)
    )


def cluster_parts(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``log(sqrt(2 pi) f(x))`` for the mixture density ``f``, and the posteriors.

    The posteriors are the probabilities of the four components given ``x``,
    of shape ``(n, 4)``.
    """
    weights, means, scales = _cluster_parameters(x)
    terms = torch.log(weights / scales) - 0.5 * ((x[..., None] - means) / scales)**2
    return torch.logsumexp(terms, dim=-1), torch.softmax(terms, dim=-1)


def cluster_code(x: torch.Tensor) -> torch.Tensor:
    """``Phi^{-1}(F(x))`` for the mixture distribution function ``F``.

    Each half uses its own tail probability, so the code stays accurate far
    from the centre.
    """
    weights, means, scales = _cluster_parameters(x)
    v = (x[..., None] - means) / scales
    lower = (weights * normal_cdf(v)).sum(-1)
    upper = (weights * normal_cdf(-v)).sum(-1)
    tiny = torch.finfo(x.dtype).tiny
    return torch.where(
        lower <= 0.5,
        torch.special.ndtri(lower.clamp_min(tiny)),
        -torch.special.ndtri(upper.clamp_min(tiny)),
    )


def cluster_quantile(t: torch.Tensor, iterations: int = 64) -> torch.Tensor:
    """``F^{-1}(Phi(t))`` by bisection and one Newton step (no gradient)."""
    with torch.no_grad():
        t = t.detach().to(DOUBLE)
        weights, means, scales = _cluster_parameters(t)
        # The quantiles of the four components bracket that of the mixture.
        candidates = means + scales * t[..., None]
        left, right = candidates.amin(-1), candidates.amax(-1)
        for _ in range(iterations):
            middle = 0.5 * (left + right)
            below = cluster_code(middle) < t
            left = torch.where(below, middle, left)
            right = torch.where(below, right, middle)
        x = 0.5 * (left + right)
        # Newton step on the smaller tail probability.
        sign = torch.where(t <= 0, 1.0, -1.0).to(DOUBLE)
        v = sign[..., None] * (x[..., None] - means) / scales
        gap = sign * ((weights * normal_cdf(v)).sum(-1) -
                      normal_cdf(-t.abs()))
        return x - gap * torch.exp(0.5 * LOG_2PI - cluster_parts(x)[0])


class ClustersLaw(Law):
    """Four unequal groups selected by one rotated latent direction.

    With ``(t, w) = z Q``, the selector is ``x = F^{-1}(Phi(t))`` for the
    mixture ``sum_k weight_k N(mean_k, scale_k^2)``. Given ``x``, the other
    coordinates are ``a(x) + exp(b(x)) w``, where ``a`` and ``b`` average the
    locations and log scales of the four groups with their posterior
    probabilities given ``x``. The response is ``(x, a + exp(b) w) R``.
    """

    name = "clusters"

    def __init__(self, d: int):
        super().__init__(d)
        frozen = frozen_parameters(d)
        self.Q, self.R = frozen["Q"], frozen["R"]
        self.location, self.b = frozen["location"], frozen["b"]
        self.log_volume = self.b.sum(-1)

    def _selector(self, t: torch.Tensor) -> torch.Tensor:
        # Implicit differentiation of F(x) = Phi(t): dx/dt = phi(t) / f(x).
        # The bisection carries no gradient, so extend it linearly around the
        # detached solution. First derivatives in t are then exact.
        x0 = cluster_quantile(t).to(t.dtype)
        slope = torch.exp(-0.5 * t.detach()**2 - cluster_parts(x0)[0])
        return x0 + (t - t.detach()) * slope

    def decode(self, z):
        u = z @ self.Q.to(z)
        x = self._selector(u[..., 0])
        posterior = cluster_parts(x)[1]
        rest = (
            posterior @ self.location.to(z) +
            torch.exp(posterior @ self.b.to(z)) * u[..., 1:]
        )
        return torch.cat((x[..., None], rest), dim=-1) @ self.R.to(z)

    def encode(self, y):
        u = y @ self.R.to(y).T
        x = u[..., 0]
        posterior = cluster_parts(x)[1]
        rest = (u[..., 1:] - posterior @ self.location.to(y)
                ) * torch.exp(-posterior @ self.b.to(y))
        return torch.cat((cluster_code(x)[..., None], rest), dim=-1) @ self.Q.to(y).T

    def log_det(self, z):
        t = z @ self.Q[:, 0].to(z)
        log_density, posterior = cluster_parts(self._selector(t))
        return -0.5 * t * t - log_density + posterior @ self.log_volume.to(z)


class RingsLaw(Law):
    """Radial scaling ``T(z) = exp(g(s)) z`` with ``s = |z|^2 / d``.

    ``g(s) = a (1 - s) / (1 + s)`` with ``a = 0.95`` stretches the centre and
    shrinks the outside. ``DT`` has the eigenvalue ``exp(g)`` in the ``d - 1``
    tangential directions and ``exp(g) (1 - 4 a s / (1 + s)^2)`` radially.
    """

    name = "rings"

    @staticmethod
    def _log_scale(s: torch.Tensor) -> torch.Tensor:
        return RINGS_AMPLITUDE * (1.0 - s) / (1.0 + s)

    def decode(self, z):
        return z * torch.exp(self._log_scale(z.square().mean(-1, keepdim=True)))

    def encode(self, y, iterations: int = 60):
        # z = exp(b) y with b + g(exp(2 b) |y|^2 / d) = 0. The left side
        # increases in b and changes sign on [-a, a].
        with torch.no_grad():
            s = y.square().mean(-1, keepdim=True)
            left = torch.full_like(s, -RINGS_AMPLITUDE)
            right = torch.full_like(s, RINGS_AMPLITUDE)
            for _ in range(iterations):
                middle = 0.5 * (left + right)
                below = middle + self._log_scale(s * torch.exp(2.0 * middle)) < 0
                left = torch.where(below, middle, left)
                right = torch.where(below, right, middle)
        return y * torch.exp(0.5 * (left + right))

    def log_det(self, z):
        s = z.square().mean(-1)
        return self.d * self._log_scale(s) + torch.log1p(
            -4.0 * RINGS_AMPLITUDE * s / (1.0 + s)**2
        )


def lambert_w(x: torch.Tensor, iterations: int = 40) -> torch.Tensor:
    """Principal branch of ``w exp(w) = x`` for ``x >= 0``, by Halley's method."""
    with torch.no_grad():
        w = torch.log1p(x)
        for _ in range(iterations):
            growth = torch.exp(w)
            residual = w * growth - x
            w = w - residual / (
                growth * (w + 1.0) - (w + 2.0) * residual / (2.0 * w + 2.0)
            )
        return w


class TailLaw(Law):
    """First coordinate sent to ``z_1 exp(0.21 z_1^2)``, the others unchanged.

    The response has a polynomial tail in that coordinate: its density decays
    like a power of ``|y_1|`` up to logarithms.
    """

    name = "tail"

    def decode(self, z):
        y = z.clone()
        y[..., 0] = z[..., 0] * torch.exp(TAIL_RATE * z[..., 0]**2)
        return y

    def encode(self, y):
        # y_1^2 = z_1^2 exp(0.42 z_1^2), so 0.42 z_1^2 = W(0.42 y_1^2).
        z = y.clone()
        z[..., 0] = y[..., 0] * torch.exp(
            -0.5 * lambert_w(2.0 * TAIL_RATE * y[..., 0]**2)
        )
        return z

    def log_det(self, z):
        square = z[..., 0]**2
        return TAIL_RATE * square + torch.log1p(2.0 * TAIL_RATE * square)


class ShearLaw(Law):
    """Pairs ``(x, t) -> (x, t + x^2 - 1)``: curved contours at no volume cost.

    An unpaired last coordinate, in odd dimension, is left unchanged.
    """

    name = "shear"

    def _bend(self, v: torch.Tensor) -> torch.Tensor:
        return v[..., 0:2 * (self.d // 2):2]**2 - 1.0

    def decode(self, z):
        y = z.clone()
        y[..., 1::2] = z[..., 1::2] + self._bend(z)
        return y

    def encode(self, y):
        z = y.clone()
        z[..., 1::2] = y[..., 1::2] - self._bend(y)
        return z

    def log_det(self, z):
        # Zero, but still attached to the graph of z.
        return 0.0 * z.sum(-1)


_LAWS = {
    "dense": DenseLaw,
    "clusters": ClustersLaw,
    "rings": RingsLaw,
    "tail": TailLaw,
    "shear": ShearLaw,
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
