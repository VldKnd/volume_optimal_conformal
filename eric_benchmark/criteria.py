"""Training criterion and training levels of the rearrangement, as two options.

``RearrangedTransportTrainer`` minimises the mean of ``log |det D(T o S)(u)|``
over Gaussian points ``u`` of a ball whose mass is drawn uniformly on an
interval. ``CriterionTrainer`` keeps its sampler, optimiser and schedule, and
adds the two choices compared on Eric's laws.

Criterion, for points ``u`` of law ``N(0, I_d)`` restricted to the ball ``B_m``:

``mean``       the mean of ``log |det D(T o S)(u)|``, the loss of the
               repository. Since ``S`` preserves the Gaussian this equals the
               mean of the log cost ``log c_T(S u)`` minus a term that does
               not depend on ``S``.
``logvolume``  the logarithm of the estimated volume of ``T(S(B_m))``,

                   log m + log mean_u exp(log c_T(S u)),

               which is the objective ``"log"`` of ``research/python/flow.py``.
               One estimate is formed per group of points that share a level,
               and the loss is the mean of the estimates over the groups.

In both cases ``log c_T(S u) = log |det D(T o S)(u)| + |u|^2 / 2 + (d / 2)
log(2 pi)``, by the Jacobian identity of a Gaussian-preserving map.

Levels: ``levels=None`` draws one mass per group, uniformly on
``coverage_mass_range`` (the behaviour of the repository). A tuple such as
``(0.5, 0.8, 0.95)`` gives these masses to the groups of every step in turn,
as ``NeuralFlow.fit(levels=...)`` does.

A group is one row of the data loader, with ``mc_samples_per_x`` points. A
step with ``b`` rows therefore holds ``b`` levels and ``b * mc_samples_per_x``
points.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from configs.trainers.rearranged_transport import RearrangedTransportTrainerConfig
from trainers.rearranged_transport import RearrangedTransportTrainer

CRITERIA = ("mean", "logvolume")
LOG_2PI = math.log(2.0 * math.pi)


class CriterionTrainer(RearrangedTransportTrainer):
    """``RearrangedTransportTrainer`` with a criterion and optional fixed levels."""

    trainer_type = "eric_benchmark_criterion_trainer"

    def __init__(
        self,
        config: RearrangedTransportTrainerConfig,
        criterion: str = "mean",
        levels: Sequence[float] | None = None,
    ):
        super().__init__(config)
        if criterion not in CRITERIA:
            raise ValueError(
                f"Unknown criterion {criterion!r}. Choose one of {CRITERIA}."
            )
        if levels is not None:
            levels = tuple(float(level) for level in levels)
            if not levels or not all(0.0 < level < 1.0 for level in levels):
                raise ValueError("levels must be masses strictly between 0 and 1.")
        self.criterion = criterion
        self.levels = levels

    def _sample_coverage_masses(
        self,
        predictor,
        batch_size: int,
        coverage_mass_range: tuple[float, float] = (0.0, 1.0),
    ) -> torch.Tensor:
        if self.levels is None:
            return RearrangedTransportTrainer._sample_coverage_masses(
                predictor=predictor,
                batch_size=batch_size,
                coverage_mass_range=coverage_mass_range,
            )
        masses = torch.tensor(
            self.levels, device=predictor.device, dtype=predictor.dtype
        )
        return masses[torch.arange(batch_size, device=predictor.device) % len(masses)]

    def _estimate_sampled_coverage_training_losses(
        self,
        predictor,
        x: torch.Tensor,
        u: torch.Tensor,
        coverage_masses: torch.Tensor,
        mc_samples_per_x: int,
    ) -> torch.Tensor:
        log_jacobian = predictor.log_det(
            x=x,
            u=u,
            **self.config.transport_log_det_options,
        )
        if self.criterion == "mean":
            return self._grouped_mean(
                weights=log_jacobian,
                mc_samples_per_x=mc_samples_per_x,
            )
        log_cost = log_jacobian + 0.5 * (u.square().sum(dim=-1) + u.shape[-1] * LOG_2PI)
        group_masses = coverage_masses.reshape(-1, mc_samples_per_x)[:, 0]
        return torch.log(group_masses) + self._grouped_log_mean_exp(
            weights=log_cost,
            mc_samples_per_x=mc_samples_per_x,
        )
