"""Independent unit exponentials convolved with isotropic Gaussian noise."""

import math
from typing import NamedTuple

import torch
from scipy.stats import gamma

from configs.datasets.synthetic.exponential_gaussian_convolution import (
    ExponentialGaussianConvolutionDatasetConfig,
)
from data.datasets.base import DatasetSplits, XYData
from data.datasets.synthetic.base import BaseSyntheticDataset

_BISECTION_STEPS = 80


class ExponentialGaussianHDR(NamedTuple):
    """Two-dimensional highest-density region ``{log p(y) >= threshold}``."""

    log_density_threshold: float
    volume: float


class ExponentialGaussianConvolutionDataset(BaseSyntheticDataset):
    """Exponential law convolved with a Gaussian, with a dummy condition.

        Y_j = E_j + s Z_j,    E_j ~ Exp(1),    Z_j ~ N(0, 1),

    with all variables independent and ``s = noise_std``. Every coordinate has
    the exponentially modified Gaussian density and distribution function

        f(y) = exp(s^2 / 2 - y) Phi(y / s - s),
        F(y) = Phi(y / s) - f(y),

    which reduce to the unit exponential law when ``s = 0``.

    The law is a product, so the optimal transport map from ``N(0, I_d)`` for
    the quadratic cost acts on each coordinate as ``T(u) = F^{-1}(Phi(u))``.
    It is exposed through ``push_u_given_x`` and ``push_y_given_x``.

    Closed forms are evaluated in double precision and cast to the configured
    dtype on return.
    """

    def __init__(self, config: ExponentialGaussianConvolutionDatasetConfig):
        self.config = config
        self._splits: DatasetSplits | None = None

        self.device = torch.device(config.device)
        self.dtype = getattr(torch, config.dtype)
        self.noise_std = config.noise_std

        self._generator = torch.Generator(device="cpu")
        self._generator.manual_seed(config.seed)

    @property
    def x_dim(self) -> int:
        return self.config.x_dim

    @property
    def y_dim(self) -> int:
        return self.config.y_dim

    @property
    def n_total(self) -> int:
        return self.config.n_train + self.config.n_calibration + self.config.n_test

    @property
    def supports_density(self) -> bool:
        return True

    @property
    def mode(self) -> torch.Tensor:
        """Return the unique mode of the density, of shape ``(y_dim,)``."""
        return torch.full(
            (self.y_dim, ),
            self._marginal_mode(),
            device=self.device,
            dtype=self.dtype,
        )

    def sample_x(self, n: int) -> torch.Tensor:
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("n must be a non-negative integer.")
        return torch.zeros(n, self.x_dim, device=self.device, dtype=self.dtype)

    def sample_conditional(
        self,
        x: torch.Tensor,
        n_samples: int = 1,
    ) -> torch.Tensor:
        """Sample from the same law for every ``x``.

        The Gaussian variables are drawn for every noise level, so datasets
        that share a seed differ only through ``noise_std``.
        """
        if (
            isinstance(n_samples, bool) or not isinstance(n_samples, int)
            or n_samples < 1
        ):
            raise ValueError("n_samples must be a positive integer.")
        if x.ndim != 2 or x.shape[1] != self.x_dim:
            raise ValueError(
                f"Expected x with shape (batch, {self.x_dim}), "
                f"got {tuple(x.shape)}."
            )

        shape = (x.shape[0], n_samples, self.y_dim)
        exponential = torch.empty(shape, dtype=self.dtype).exponential_(
            generator=self._generator
        )
        gaussian = torch.randn(shape, generator=self._generator, dtype=self.dtype)
        return (exponential + self.noise_std * gaussian).to(self.device)

    def push_u_given_x(
        self,
        u: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the exact optimal transport map to latent points."""
        self._validate_x_and_point(x=x, point=u)
        return self._marginal_transport(self._to_double(u)).to(self.dtype)

    def push_y_given_x(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the inverse optimal transport map to target points.

        Points outside the support, which exist only when ``noise_std = 0``,
        are sent to minus infinity.
        """
        self._validate_x_and_point(x=x, point=y)
        y = self._to_double(y)
        cdf = self._marginal_cdf(y)
        # The smaller of the two tails keeps full relative precision.
        u = torch.where(
            cdf < 0.5,
            torch.special.ndtri(cdf),
            -torch.special.ndtri(self._marginal_survival(y)),
        )
        return u.to(self.dtype)

    def log_det(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``log det D_u T(u)`` for the exact optimal transport map.

        The result is differentiable once with respect to ``u``, as needed to
        train a rearrangement on top of the exact map.
        """
        self._validate_x_and_point(x=x, point=u)
        u = self._to_double(u)
        log_gaussian = _log_gaussian_density(u)
        log_target = self._marginal_log_density(self._marginal_transport(u))
        return (log_gaussian - log_target).sum(dim=-1).to(self.dtype)

    def log_prob(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        """Return the exact log-density, minus infinity outside the support."""
        self._validate_x_and_point(x=x, point=y)
        log_density = self._marginal_log_density(self._to_double(y))
        return log_density.sum(dim=-1).to(self.dtype)

    def hdr(
        self,
        coverage: float,
        grid_size: int = 2_000,
    ) -> ExponentialGaussianHDR:
        """Return the two-dimensional HDR holding probability ``coverage``.

        Without noise the region is the triangle ``y_1 + y_2 <= q``, where
        ``q`` is a Gamma(2) quantile. With noise the threshold is the
        ``1 - coverage`` quantile of ``log p(Y)`` and the volume is
        ``E[1{Y in HDR} / p(Y)]``. Both are integrated on a tensor grid of
        ``grid_size`` equally likely marginal quantiles, without sampling.
        """
        self._validate_hdr_arguments(coverage)

        if self.noise_std == 0.0:
            quantile = float(gamma.ppf(coverage, 2))
            return ExponentialGaussianHDR(
                log_density_threshold=-quantile,
                volume=0.5 * quantile**2,
            )

        probabilities = (torch.arange(grid_size, dtype=torch.float64) + 0.5) / grid_size
        marginal = self._marginal_log_density(
            self._marginal_transport(torch.special.ndtri(probabilities))
        )
        log_density = (marginal[:, None] + marginal[None, :]).flatten()
        log_density = log_density.sort(descending=True).values
        count = max(1, round(coverage * log_density.numel()))
        return ExponentialGaussianHDR(
            log_density_threshold=float(log_density[count - 1]),
            volume=float(torch.exp(-log_density[:count]).sum() / log_density.numel()),
        )

    def hdr_boundary(
        self,
        coverage: float,
        n_points: int = 720,
    ) -> torch.Tensor:
        """Return the closed boundary polygon of the two-dimensional HDR.

        The density is log-concave, hence every HDR is convex and each ray
        leaving the mode crosses its boundary once.

        Returns:
            boundary: (n_points + 1, 2), or the (4, 2) closed triangle when
                ``noise_std = 0``.
        """
        threshold = self.hdr(coverage).log_density_threshold

        if self.noise_std == 0.0:
            q = -threshold
            return torch.tensor(
                [[0.0, 0.0], [q, 0.0], [0.0, q], [0.0, 0.0]],
                device=self.device,
                dtype=self.dtype,
            )

        angles = torch.linspace(0.0, 2.0 * math.pi, n_points + 1, dtype=torch.float64)
        directions = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
        mode = self._marginal_mode()

        def is_inside(radius: torch.Tensor) -> torch.Tensor:
            points = mode + radius[:, None] * directions
            return self._marginal_log_density(points).sum(dim=-1) >= threshold

        low = torch.zeros(n_points + 1, dtype=torch.float64)
        high = torch.ones(n_points + 1, dtype=torch.float64)
        while (inside := is_inside(high)).any():
            high = torch.where(inside, 2.0 * high, high)
        radius = _bisect(is_inside, low, high)
        boundary = mode + radius[:, None] * directions
        return boundary.to(device=self.device, dtype=self.dtype)

    def prepare(self) -> None:
        x, y = self.sample_joint(self.n_total)
        n_train = self.config.n_train
        n_calibration = self.config.n_calibration

        self._splits = DatasetSplits(
            train=XYData(x=x[:n_train], y=y[:n_train]),
            calibration=XYData(
                x=x[n_train:n_train + n_calibration],
                y=y[n_train:n_train + n_calibration],
            ),
            test=XYData(
                x=x[n_train + n_calibration:],
                y=y[n_train + n_calibration:],
            ),
        )

    def get_splits(self) -> DatasetSplits:
        if self._splits is None:
            self.prepare()
        assert self._splits is not None
        return self._splits

    def _to_double(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(device=self.device, dtype=torch.float64)

    def _marginal_log_density(self, y: torch.Tensor) -> torch.Tensor:
        s = self.noise_std
        if s == 0.0:
            return torch.where(y >= 0.0, -y, -torch.inf)
        return 0.5 * s**2 - y + torch.special.log_ndtr(y / s - s)

    def _marginal_cdf(self, y: torch.Tensor) -> torch.Tensor:
        if self.noise_std == 0.0:
            return -torch.expm1(-y.clamp_min(0.0))
        cdf = (
            torch.special.ndtr(y / self.noise_std) -
            torch.exp(self._marginal_log_density(y))
        )
        return cdf.clamp_min(0.0)

    def _marginal_survival(self, y: torch.Tensor) -> torch.Tensor:
        if self.noise_std == 0.0:
            return torch.exp(-y.clamp_min(0.0))
        survival = (
            torch.special.ndtr(-y / self.noise_std) +
            torch.exp(self._marginal_log_density(y))
        )
        return survival.clamp_max(1.0)

    def _marginal_transport(self, u: torch.Tensor) -> torch.Tensor:
        """Return ``F^{-1}(Phi(u))`` for double precision ``u``.

        The result is differentiable once with respect to ``u``. Autograd
        cannot see through the bisection used with noise, so its derivative
        ``phi(u) / f(T(u))`` is attached explicitly.
        """
        if self.noise_std == 0.0:
            return -torch.special.log_ndtr(-u)

        with torch.no_grad():
            y = self._bisect_marginal_transport(u)
            slope = torch.exp(_log_gaussian_density(u) - self._marginal_log_density(y))
        return y + slope * (u - u.detach())

    def _bisect_marginal_transport(self, u: torch.Tensor) -> torch.Tensor:
        s = self.noise_std
        lower_tail = torch.special.ndtr(u)
        upper_tail = torch.special.ndtr(-u)

        def is_below(y: torch.Tensor) -> torch.Tensor:
            return torch.where(
                u < 0.0,
                self._marginal_cdf(y) < lower_tail,
                self._marginal_survival(y) > upper_tail,
            )

        # E >= 0 gives T(u) >= s u. A union bound over E and Z, each with
        # half of the upper tail probability, gives the other end.
        low = s * u
        high = (
            math.log(2.0) - torch.special.log_ndtr(-u) -
            s * torch.special.ndtri(0.5 * upper_tail)
        )
        return _bisect(is_below, low, high)

    def _marginal_mode(self) -> float:
        s = self.noise_std
        if s == 0.0:
            return 0.0

        def is_increasing(y: torch.Tensor) -> torch.Tensor:
            z = y / s - s
            return torch.exp(_log_gaussian_density(z) - torch.special.log_ndtr(z)) > s

        # The density is decreasing at the mean, which is one, and
        # increasing at zero, because phi(-s) / Phi(-s) > s.
        low = torch.zeros((), dtype=torch.float64)
        high = torch.ones((), dtype=torch.float64)
        return float(_bisect(is_increasing, low, high))

    def _validate_x_and_point(self, x: torch.Tensor, point: torch.Tensor) -> None:
        if x.ndim != 2 or x.shape[1] != self.x_dim:
            raise ValueError(
                f"Expected x with shape (batch, {self.x_dim}), "
                f"got {tuple(x.shape)}."
            )
        if point.ndim != 2 or point.shape[1] != self.y_dim:
            raise ValueError(
                f"Expected points with shape (batch, {self.y_dim}), "
                f"got {tuple(point.shape)}."
            )
        if x.shape[0] != point.shape[0]:
            raise ValueError(
                "x and the points must have matching batch sizes, got "
                f"{x.shape[0]} and {point.shape[0]}."
            )

    def _validate_hdr_arguments(self, coverage: float) -> None:
        if self.y_dim != 2:
            raise NotImplementedError(
                f"HDRs are implemented for y_dim=2 only, got {self.y_dim}."
            )
        if not 0.0 < coverage < 1.0:
            raise ValueError("coverage must lie strictly between zero and one.")


def _log_gaussian_density(z: torch.Tensor) -> torch.Tensor:
    return -0.5 * (z.square() + math.log(2.0 * math.pi))


def _bisect(is_below, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Locate elementwise where a decreasing predicate turns false."""
    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (low + high)
        below = is_below(middle)
        low = torch.where(below, middle, low)
        high = torch.where(below, high, middle)
    return 0.5 * (low + high)
