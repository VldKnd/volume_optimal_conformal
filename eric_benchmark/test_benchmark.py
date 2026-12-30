"""Checks that the five laws are those of ``research/python/transfer``.

    PYTHONPATH=src python -m unittest discover -s eric_benchmark -v

Nothing is trained here: the estimators are checked on maps with a known
answer. ``OriginalCodeTest`` compares with the code of the Overleaf repository
itself and is skipped when no checkout is found next to this repository or
under ``RESEARCH_CHECKOUT``.
"""

import contextlib
import csv
import importlib.util
import io
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammaincinv, lambertw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from laws import (  # noqa: E402
    CLUSTER_WEIGHTS, DIMENSIONS, LAW_NAMES, FixedTransport, cluster_parts,
    frozen_parameters, lambert_w, make_law
)
from criteria import CriterionTrainer  # noqa: E402
from evaluate import evaluate, sample_ball  # noqa: E402
from references import (  # noqa: E402
    ball_radius, calibration_count, cutoff_upper_bound, cutoff_weights,
    published_methods, reference
)

DOUBLE = torch.float64
LOG_2PI = math.log(2.0 * math.pi)
CHECKOUT = Path(
    os.environ.get(
        "RESEARCH_CHECKOUT",
        Path(__file__).resolve().parents[2] / "2026_volume_optimal_conformal",
    )
)


def sample(n, d, seed=0, scale=1.3):
    generator = torch.Generator().manual_seed(seed)
    return scale * torch.randn(n, d, generator=generator, dtype=DOUBLE)


def all_laws(dimensions=DIMENSIONS):
    for name in LAW_NAMES:
        for d in dimensions:
            yield name, d, make_law(name, d)


class FrozenPointsTest(unittest.TestCase):
    """Eight points per law and dimension, computed by the original code."""

    def test_decode_encode_and_cost(self):
        for name, d, law in all_laws():
            frozen = frozen_parameters(d)
            z, y, cost = frozen["points"], frozen[f"{name}_y"], frozen[f"{name}_log"]
            for label, found, expected in (
                ("decode", law.decode(z), y),
                ("encode", law.encode(y), z),
                ("log_cost", law.log_cost(z), cost),
            ):
                self.assertLess(
                    float((found - expected).abs().max()),
                    2e-10,
                    msg=f"{name} d={d} {label}"
                )

    def test_cost_has_a_finite_gradient(self):
        for name, d, law in all_laws():
            z = frozen_parameters(d)["points"].clone().requires_grad_(True)
            gradient = torch.autograd.grad(law.log_cost(z).sum(), z)[0]
            self.assertTrue(bool(torch.isfinite(gradient).all()), msg=f"{name} d={d}")


class LawTest(unittest.TestCase):

    def test_round_trip(self):
        for name, d, law in all_laws():
            z = sample(500, d)
            y = law.decode(z)
            self.assertLess(
                float((law.encode(y) - z).abs().max()), 1e-9, msg=f"{name} d={d}"
            )
            # Relative, because the tail law sends z = 5 to about 1,000.
            error = (law.decode(law.encode(y)) - y).abs() / (1.0 + y.abs())
            self.assertLess(float(error.max()), 1e-9, msg=f"{name} d={d}")

    def test_log_det_matches_autograd_jacobian(self):
        for name, d, law in all_laws((8, 16)):
            for z in sample(4, d, seed=1):
                jacobian = torch.autograd.functional.jacobian(
                    lambda v: law.decode(v[None])[0], z
                )
                expected = torch.linalg.slogdet(jacobian)[1]
                found = law.log_det(z[None])[0]
                self.assertAlmostEqual(
                    float(found), float(expected), places=8, msg=f"{name} d={d}"
                )

    def test_cost_gradient_matches_finite_differences(self):
        step = 1e-6
        for name, d, law in all_laws((8, 16)):
            z = sample(64, d, seed=2).requires_grad_(True)
            gradient = torch.autograd.grad(law.log_cost(z).sum(), z)[0]
            direction = sample(64, d, seed=3, scale=1.0)
            direction = direction / direction.norm(dim=1, keepdim=True)
            numeric = (
                law.log_cost(z.detach() + step * direction) -
                law.log_cost(z.detach() - step * direction)
            ) / (2 * step)
            found = (gradient * direction).sum(1)
            error = (found - numeric).abs() / (1.0 + numeric.abs())
            self.assertLess(float(error.max()), 1e-6, msg=f"{name} d={d}")

    def test_cost_is_minus_log_density_for_clusters(self):
        # Written from the definition: a mixture in the first rotated
        # coordinate x, then independent N(a_j(x), exp(2 b_j(x))) given x.
        for d in DIMENSIONS:
            law, frozen = make_law("clusters", d), frozen_parameters(d)
            z = sample(300, d, seed=4)
            u = law.decode(z) @ frozen["R"].T
            log_density, posterior = cluster_parts(u[:, 0])
            location = posterior @ frozen["location"]
            log_scale = posterior @ frozen["b"]
            standard = (u[:, 1:] - location) * torch.exp(-log_scale)
            expected = (
                0.5 * LOG_2PI - log_density + log_scale.sum(1) +
                0.5 * (d - 1) * LOG_2PI + 0.5 * standard.square().sum(1)
            )
            self.assertLess(
                float((law.log_cost(z) - expected).abs().max()), 1e-9, msg=f"d={d}"
            )

    def test_dense_log_det_is_bounded(self):
        for d in DIMENSIONS:
            log_det = make_law("dense", d).log_det(sample(4000, d, seed=5, scale=2.0))
            self.assertLessEqual(float(log_det.abs().max()), 5.25)

    def test_shear_is_a_null_control(self):
        law, z = make_law("shear", 8), sample(100, 8, seed=6)
        self.assertEqual(float(law.log_det(z).abs().max()), 0.0)
        expected = 0.5 * (8 * LOG_2PI + z.square().sum(1))
        self.assertLess(float((law.log_cost(z) - expected).abs().max()), 1e-12)

    def test_rings_is_radial(self):
        law, z = make_law("rings", 8), sample(100, 8, seed=7)
        y = law.decode(z)
        cosine = (y * z).sum(1) / (y.norm(dim=1) * z.norm(dim=1))
        self.assertLess(float((cosine - 1.0).abs().max()), 1e-12)
        rotation = torch.linalg.qr(sample(8, 8, seed=8))[0]
        difference = law.log_cost(z @ rotation) - law.log_cost(z)
        self.assertLess(float(difference.abs().max()), 1e-10)

    def test_lambert_w(self):
        x = torch.tensor(
            [0.0, 1e-12, 1e-3, 0.5, 1.0, 10.0, 1e5, 1e20, 1e100], dtype=DOUBLE
        )
        expected = torch.from_numpy(lambertw(x.numpy()).real)
        error = (lambert_w(x) - expected).abs() / (1.0 + expected)
        self.assertLess(float(error.max()), 1e-14)

    def test_dense_and_clusters_need_a_frozen_dimension(self):
        for name in ("dense", "clusters"):
            with self.assertRaises(ValueError):
                make_law(name, 10)
        for name in ("rings", "tail", "shear"):
            self.assertEqual(make_law(name, 5).decode(sample(3, 5)).shape, (3, 5))

    def test_fixed_transport_interface(self):
        law = make_law("clusters", 8)
        transport, u = FixedTransport(law), sample(10, 8, seed=9)
        x = torch.zeros(10, 1, dtype=DOUBLE)
        y = transport.pushforward(x, u)
        self.assertTrue(torch.equal(y, law.decode(u)))
        self.assertLess(float((transport.pullback(x, y) - u).abs().max()), 1e-9)
        self.assertTrue(torch.equal(transport.log_det(x, u), law.log_det(u)))


class SampleTest(unittest.TestCase):
    """Draws ``y = T(z)`` have the stated shape."""

    def test_draws_are_reproducible(self):
        law = make_law("dense", 8)
        z, y = law.sample(50, seed=3)
        z_again, y_again = law.sample(50, seed=3)
        self.assertTrue(torch.equal(z, z_again) and torch.equal(y, y_again))
        self.assertEqual((y.shape, y.dtype), ((50, 8), DOUBLE))
        self.assertFalse(torch.equal(y, law.sample(50, seed=4)[1]))

    def test_clusters_has_four_groups_with_the_stated_weights(self):
        n = 200_000
        for d in (8, 16):
            law = make_law("clusters", d)
            _, y = law.sample(n, seed=10)
            selector = (y @ law.R.T)[:, 0]
            group = cluster_parts(selector)[1].argmax(1)
            share = torch.bincount(group, minlength=4) / n
            for found, weight in zip(share.tolist(), CLUSTER_WEIGHTS):
                # Five standard errors; the groups overlap by less than 1e-3.
                bound = 5 * math.sqrt(weight * (1 - weight) / n) + 1e-3
                self.assertLess(abs(found - weight), bound, msg=f"d={d}")

    def test_shear_moments(self):
        _, y = make_law("shear", 8).sample(400_000, seed=11)
        # y_even = x is N(0, 1) and y_odd = t + x^2 - 1 has mean 0, variance 3.
        self.assertLess(float(y.mean(0).abs().max()), 0.02)
        variance = y.var(0)
        self.assertLess(float((variance[0::2] - 1.0).abs().max()), 0.02)
        self.assertLess(float((variance[1::2] - 3.0).abs().max()), 0.05)

    def test_tail_is_heavy_in_the_first_coordinate_only(self):
        _, y = make_law("tail", 8).sample(400_000, seed=12)
        beyond = (y.abs() > 6.0).double().mean(0)
        # P(|z| > 6) is 2e-9 for a Gaussian; z exp(0.21 z^2) > 6 from z = 2.18.
        self.assertAlmostEqual(float(beyond[0]), 0.0293, delta=0.002)
        self.assertEqual(float(beyond[1:].max()), 0.0)


class ReferenceTest(unittest.TestCase):
    """The stored volumes are those of this implementation."""

    def estimate(self, name, d, mass, replicates=16, size=1 << 15, seed=0):
        """Ball and minimum volume from Gaussian points stratified by radius."""
        law, generator = make_law(name, d), torch.Generator().manual_seed(seed)
        position = (torch.arange(size, dtype=DOUBLE) + 0.5) / size
        rows = []
        for _ in range(replicates):
            rank = (
                torch.arange(size, dtype=DOUBLE) +
                torch.rand(size, generator=generator, dtype=DOUBLE)
            ) / size
            radius = torch.from_numpy(np.sqrt(2 * gammaincinv(d / 2, rank.numpy())))
            z = torch.randn(size, d, generator=generator, dtype=DOUBLE)
            z = z * (radius / z.norm(dim=1))[:, None]
            cost = torch.exp(law.log_cost(z))
            rows.append((
                float((cost * (rank <= mass)).mean()),
                float((torch.sort(cost).values * (position <= mass)).mean()),
            ))
        rows = np.array(rows)
        return rows.mean(0), rows.std(0, ddof=1) / math.sqrt(replicates)

    def test_ball_and_minimum_volume_at_95(self):
        for name in LAW_NAMES:
            for d in (8, 16):
                stored = reference(name, d, 0.95)
                (ball, minimum), (ball_se, minimum_se) = self.estimate(name, d, 0.95)
                stored_se = 0.0 if stored.exact else stored.relative_error
                for label, found, se, expected in (
                    ("ball", ball, ball_se, stored.ball),
                    ("minimum", minimum, minimum_se, stored.minimum),
                ):
                    # Four standard errors, plus 0.2% for the finite strata.
                    bound = 4 * math.hypot(se / expected, stored_se) + 2e-3
                    self.assertLess(
                        abs(found / expected - 1.0), bound, msg=f"{name} d={d} {label}"
                    )
                self.assertGreaterEqual(stored.ball, stored.minimum * (1 - 1e-10))

    def test_ball_is_optimal_for_shear(self):
        for d in DIMENSIONS:
            stored = reference("shear", d, 0.95)
            self.assertAlmostEqual(stored.ball / stored.minimum, 1.0, places=10)
            # Volume of the Euclidean ball of Gaussian mass 0.95.
            log_volume = (
                0.5 * d * math.log(2 * math.pi * gammaincinv(0.5 * d, 0.95)) -
                math.lgamma(1 + 0.5 * d)
            )
            self.assertAlmostEqual(math.log(stored.ball), log_volume, places=10)


class CutoffTest(unittest.TestCase):

    def test_nominal_weight_is_an_indicator(self):
        rank = np.array([0.1, 0.95, 0.9500001, 0.99])
        self.assertEqual(cutoff_weights(rank, 0.95, 0).tolist(), [1.0, 1.0, 0.0, 0.0])
        self.assertEqual(cutoff_upper_bound(0.95, 0), 0.95)

    def test_calibrated_weight_integrates_to_the_expected_coverage(self):
        # E[w(U)] = E[Q] = k / (n + 1) for a uniform rank U.
        for n in (4000, 64000):
            top = cutoff_upper_bound(0.95, n)
            rank = np.linspace(0.90, top, 400_001)
            weight = cutoff_weights(rank, 0.95, n)
            self.assertEqual(float(weight[0]), 1.0)
            self.assertLess(float(weight[-1]), 1e-11)
            step = rank[1] - rank[0]
            integral = 0.90 + step * (weight.sum() - 0.5 * (weight[0] + weight[-1]))
            expected = calibration_count(0.95, n) / (n + 1)
            self.assertAlmostEqual(integral, expected, places=9)
            self.assertAlmostEqual(
                reference("rings", 8, 0.95, n).target_coverage, expected, places=12
            )

    def test_published_methods(self):
        found = published_methods("clusters", 8, 0.95, 64000)
        stored = reference("clusters", 8, 0.95, 64000)
        self.assertAlmostEqual(
            found["ball"], stored.calibrated_ball / stored.calibrated_minimum, places=9
        )
        self.assertEqual(set(found), {"ball", "80", "320", "shared", "nested"})


class EvaluationTest(unittest.TestCase):
    """The estimators on maps whose region is the ball itself."""

    def test_ball_sample_and_its_density(self):
        generator = torch.Generator().manual_seed(0)
        u, log_density = sample_ball(100_000, 8, 0.95, generator, DOUBLE)
        self.assertLessEqual(float(u.norm(dim=1).max()), ball_radius(8, 0.95))
        # The density integrates to one: E[1 / p] is the volume of the ball,
        # and E[phi / p] is its Gaussian mass.
        volume = math.pi**4 * ball_radius(8, 0.95)**8 / math.gamma(5.0)
        self.assertAlmostEqual(float(torch.exp(-log_density).mean()) / volume, 1, 2)
        gaussian = -0.5 * (8 * LOG_2PI + u.square().sum(1))
        self.assertAlmostEqual(float(torch.exp(gaussian - log_density).mean()), 0.95, 2)

    def test_identity_map(self):
        for name, d in (("shear", 8), ("tail", 8), ("rings", 16)):
            rows = evaluate(
                lambda u: u,
                lambda z: z,
                make_law(name, d),
                n_forward=100_000,
                n_inverse=50_000
            )
            self.assertEqual([row.n_cal for row in rows], [0, 4000, 64000])
            for row in rows:
                label = f"{name} d={d} n_cal={row.n_cal}"
                self.assertAlmostEqual(row.forward.ratio, 1.0, places=12, msg=label)
                self.assertAlmostEqual(row.inverse.ratio, 1.0, places=12, msg=label)
                self.assertAlmostEqual(row.ours_over_min, row.ball_over_min, places=9)
                self.assertLess(
                    abs(row.coverage - row.target_coverage),
                    4 * row.coverage_se,
                    msg=label
                )
                # Monte Carlo volume of the ball against the stored one.
                self.assertLess(abs(row.ball_check - 1.0), 0.05, msg=label)

    def test_rotation_keeps_the_volume(self):
        # A rotation preserves the Gaussian and every centred ball, so the
        # region is unchanged although no point stays in place.
        rotation = torch.linalg.qr(sample(8, 8, seed=14))[0]
        rows = evaluate(
            lambda u: u @ rotation,
            lambda z: z @ rotation.T,
            make_law("tail", 8),
            n_forward=100_000,
            n_inverse=50_000
        )
        for row in rows:
            self.assertLess(
                abs(row.forward.ratio - 1.0),
                4 * row.forward.standard_error,
                msg=f"n_cal={row.n_cal}"
            )
            self.assertAlmostEqual(row.inverse.ratio, 1.0, places=12)


class CriterionTest(unittest.TestCase):
    """The two training criteria and the fixed training levels of ``criteria.py``."""

    @staticmethod
    def setting(name, d, n, criterion="mean", levels=None):
        from configs.trainers.rearranged_transport import (
            RearrangedTransportTrainerConfig
        )
        from run import build, build_parser
        predictor = build(name, d, 0, build_parser().parse_args([]))
        trainer = CriterionTrainer(
            RearrangedTransportTrainerConfig(
                epochs=1, mc_samples_per_x=n, verbose=False
            ),
            criterion=criterion,
            levels=levels,
        )
        return predictor, trainer

    @staticmethod
    def points(predictor, trainer, groups, n, seed=1):
        torch.manual_seed(seed)
        masses = trainer._sample_coverage_masses(
            predictor=predictor, batch_size=groups
        ).repeat_interleave(n)
        radii = trainer._ball_radii(masses, predictor.y_dim)
        u = trainer._sample_training_points(
            len(masses), predictor.y_dim, masses, radii, predictor.device,
            predictor.dtype
        )
        return torch.zeros(len(u), 1, dtype=u.dtype), u, masses

    def test_fixed_levels_are_dealt_in_turn(self):
        predictor, trainer = self.setting("shear", 8, 4, levels=(0.5, 0.8, 0.95))
        masses = trainer._sample_coverage_masses(predictor=predictor, batch_size=6)
        self.assertEqual(masses.tolist(), [0.5, 0.8, 0.95, 0.5, 0.8, 0.95])
        self.assertEqual(masses.dtype, DOUBLE)
        _, u, repeated = self.points(predictor, trainer, 3, 2000)
        radii = torch.tensor([ball_radius(8, m) for m in (0.5, 0.8, 0.95)])
        norms = u.norm(dim=1).reshape(3, 2000)
        self.assertTrue(bool((norms.max(dim=1).values <= radii).all()))
        # Points of a group are Gaussian in its ball: half lie in the ball of
        # half its mass.
        inner = torch.tensor([ball_radius(8, m / 2) for m in (0.5, 0.8, 0.95)])
        share = (norms <= inner[:, None]).double().mean(dim=1)
        self.assertLess(float((share - 0.5).abs().max()), 0.05)

    def test_levels_are_drawn_on_the_range_without_fixed_levels(self):
        predictor, trainer = self.setting("shear", 8, 4)
        torch.manual_seed(0)
        masses = trainer._sample_coverage_masses(
            predictor=predictor, batch_size=2000, coverage_mass_range=(0.9, 1.0)
        )
        self.assertGreaterEqual(float(masses.min()), 0.9)
        self.assertLess(float(masses.max()), 1.0)
        self.assertGreater(float(masses.std()), 0.02)

    def test_invalid_settings_are_refused(self):
        with self.assertRaises(ValueError):
            self.setting("shear", 8, 4, criterion="volume")
        with self.assertRaises(ValueError):
            self.setting("shear", 8, 4, levels=(0.5, 1.0))

    def test_mean_is_the_loss_of_the_repository(self):
        from trainers.rearranged_transport import RearrangedTransportTrainer
        predictor, trainer = self.setting("tail", 8, 50, levels=(0.5, 0.95))
        x, u, masses = self.points(predictor, trainer, 4, 50)
        with torch.no_grad():
            found = trainer._estimate_sampled_coverage_training_losses(
                predictor, x, u, masses, 50
            )
            expected = RearrangedTransportTrainer(
                trainer.config
            )._estimate_sampled_coverage_training_losses(predictor, x, u, masses, 50)
        self.assertEqual(found.shape, (4, ))
        self.assertTrue(torch.equal(found, expected))

    def test_logvolume_is_the_log_volume_of_the_ball_before_training(self):
        # The flow starts at the identity, so the estimate is that of T(B_m).
        n = 20_000
        predictor, trainer = self.setting(
            "tail", 8, n, criterion="logvolume", levels=(0.8, 0.95)
        )
        x, u, masses = self.points(predictor, trainer, 2, n)
        with torch.no_grad():
            self.assertTrue(
                torch.equal(predictor.rearrangement_pushforward(x[:8], u[:8]), u[:8])
            )
            found = trainer._estimate_sampled_coverage_training_losses(
                predictor, x, u, masses, n
            )
        for value, mass in zip(found.tolist(), (0.8, 0.95)):
            expected = math.log(reference("tail", 8, mass).ball)
            self.assertLess(abs(value - expected), 0.05, msg=f"mass {mass}")

    def test_logvolume_is_the_objective_of_the_original_flow(self):
        # log m + log mean exp(log c(S u)), as in NeuralFlow.fit(objective="log").
        predictor, trainer = self.setting(
            "clusters", 8, 64, criterion="logvolume", levels=(0.5, 0.8, 0.95)
        )
        x, u, masses = self.points(predictor, trainer, 3, 64)
        law = predictor.transport_predictor.law
        with torch.no_grad():
            found = trainer._estimate_sampled_coverage_training_losses(
                predictor, x, u, masses, 64
            )
            cost = law.log_cost(predictor.rearrangement_pushforward(x, u))
        expected = torch.log(torch.tensor([0.5, 0.8, 0.95], dtype=DOUBLE)) + (
            torch.logsumexp(cost.reshape(3, 64), dim=1) - math.log(64)
        )
        self.assertLess(float((found - expected).abs().max()), 1e-10)

    def test_short_runs(self):
        from run import build_parser, run
        common = [
            "--epochs", "1", "--n-forward", "2000", "--n-inverse", "1000",
            "--eval-steps", "20", "--train-steps", "4"
        ]
        settings = {
            "mean": ["--levels", "0.95", "--conditions", "4", "--batch-size", "1"],
            "logvolume": [
                "--levels", "0.5", "0.8", "0.95", "--conditions", "6",
                "--batch-size", "3"
            ],
        }
        for criterion, options in settings.items():
            args = build_parser().parse_args(
                common + options + ["--criterion", criterion, "--mc-samples", "32"]
            )
            rows = run("tail", 8, 0, args)
            self.assertEqual([row["n_cal"] for row in rows], [0, 4000, 64000])
            for row in rows:
                self.assertEqual(row["criterion"], criterion)
                self.assertEqual(row["train_high"], 0.95)
                self.assertEqual(row["samples_per_step"], 32 * row["groups_per_step"])
                for key in ("coverage", "ours_over_min", "loss_last_epoch"):
                    self.assertTrue(math.isfinite(row[key]), msg=f"{criterion} {key}")
        self.assertEqual(rows[0]["train_levels"], "0.5 0.8 0.95")
        self.assertEqual(rows[0]["optimiser_steps"], 2)

    def test_unbalanced_levels_are_refused(self):
        from run import build_parser, check_levels
        args = build_parser().parse_args(
            ["--levels", "0.5", "0.8", "0.95", "--batch-size", "4"]
        )
        with self.assertRaises(SystemExit):
            check_levels(8, args)


def _real_data_ready() -> bool:
    """The real-data code of the checkout needs Python 3.11 and pandas."""
    if sys.version_info < (3, 11):
        return False
    transfer = CHECKOUT / "research" / "python" / "transfer"
    if not (transfer / "real_repeated.py").is_file():
        return False
    return importlib.util.find_spec("pandas") is not None


@unittest.skipUnless(
    _real_data_ready(),
    f"no real-data code of the Overleaf repository at {CHECKOUT}, or no pandas"
)
class RealDataTest(unittest.TestCase):
    """``real.py`` on a stand-in task with the layout of ``prepare``.

    No UCI archive is read. The transport, the scores, the cutoffs and the
    volumes go through the code of the checkout and through ``real.py``.
    """

    @classmethod
    def setUpClass(cls):
        import real
        cls.real = real
        cls.rr = rr = real.original(CHECKOUT)
        rng = np.random.default_rng(5)

        def draw(n):
            z = rng.normal(size=(n, 3))
            y = z.copy()
            y[:, 1] += 0.8 * (z[:, 0]**2 - 1)
            y[:, 2] *= np.exp(0.5 * np.tanh(z[:, 0]))
            return y

        train = draw(6000)
        sd = train.std(0)
        observations = draw(max(rr.SIZES) + rr.NTEST) / sd
        cls.data = (
            np.ascontiguousarray(train / sd), np.ascontiguousarray(observations),
            np.arange(rr.NTEST) // 8, [6000, max(rr.SIZES), rr.NTEST], sd,
            np.ones(len(observations))
        )
        cls.args = real.build_parser().parse_args([
            "--epochs", "1", "--steps-per-epoch", "4", "--checkout", str(CHECKOUT)
        ])
        cls.fit = real.Fit(rr, "roads", 7511, cls.data, cls.args)

    def test_law_is_the_fitted_transport(self):
        fit, z = self.fit, sample(200, 3, seed=20)
        difference = fit.law.log_cost(z) - fit.model.torch_log_cost(z)
        self.assertLess(float(difference.abs().max()), 1e-12)
        round_trip = fit.law.encode(fit.law.decode(z)) - z
        self.assertLess(float(round_trip.abs().max()), 1e-9)
        decoded = fit.law.decode(z).numpy() - fit.model.decode(z.numpy())
        self.assertLess(float(np.abs(decoded).max()), 1e-12)

    def test_cutoff_is_the_stated_order_statistic(self):
        scores = np.concatenate([
            np.random.default_rng(0).permutation(8000) / 8000 + 5e-5,
            np.full(self.rr.NTEST, 0.5)
        ])
        cuts = self.real.calibrate(scores, (4000, 8000), self.rr.NTEST, 0.95)
        for n in (4000, 8000):
            expected = np.sort(scores[:n])[math.ceil((n + 1) * 0.95) - 1]
            self.assertEqual(cuts[n][0], expected)
            self.assertTrue(cuts[n][1].all())

    def test_integration_points_and_ball_volume(self):
        real = self.real
        for points in (real.coarse_points(6), real.sobol_points(6, 0, 10)):
            self.assertLessEqual(float(np.linalg.norm(points, axis=1).max()), 1.0)

        class Identity:  # the Gaussian itself: c(z) = exp(const + |z|^2 / 2)
            d, const = 6, 3 * LOG_2PI

            @staticmethod
            def log_cost(z):
                return 3 * LOG_2PI + 0.5 * np.square(z).sum(1)

        for power in (0, 10):
            volume, error, _ = real.integrate(Identity, None, {8000: 0.95}, power)[8000]
            squared_radius = 2 * gammaincinv(3, 0.95)
            expected = math.pi**3 * squared_radius**3 / math.gamma(4)
            self.assertAlmostEqual(volume / expected, 1.0, places=10)
            self.assertLess(error / volume, 1e-10)

    def test_untrained_flow_gives_the_ball(self):
        real, fit = self.real, self.fit
        settings = real.training_settings("all", "mean", 0.95, self.args)
        import run
        predictor = run.build("roads", 3, 0, settings, law=fit.law)
        push, pull = real.flow_maps(predictor, 20)
        scores = real.gaussian_rank(pull(fit.latent))
        difference = scores - real.gaussian_rank(fit.latent)
        self.assertLess(float(np.abs(difference).max()), 1e-12)
        measured = fit.measure("identity", scores, push)
        for n in self.rr.SIZES:
            self.assertAlmostEqual(
                measured[n]["cutoff"], fit.ball[n]["cutoff"], places=12
            )
            self.assertAlmostEqual(
                measured[n]["volume"] / fit.ball[n]["volume"], 1.0, places=10
            )

    def test_schemes(self):
        settings = self.real.training_settings
        args = self.real.build_parser().parse_args(["--checkout", str(CHECKOUT)])
        only = settings("only", "mean", 0.95, args)
        band = settings("band", "logvolume", 0.95, args)
        every = settings("all", "mean", 0.95, args)
        self.assertEqual(
            (only.levels, only.batch_size, only.mc_samples), ([0.95], 1, 480)
        )
        self.assertEqual((band.levels, band.mass_range), (None, [0.93, 0.97]))
        self.assertEqual(
            (band.batch_size, band.mc_samples, band.conditions), (6, 80, 600)
        )
        self.assertEqual((every.mass_range, every.criterion), ([0.0, 1.0], "mean"))
        self.assertEqual(band.criterion, "logvolume")

    def test_short_fits_and_rows(self):
        cases = (("all", "mean"), ("band", "mean"), ("only", "logvolume"))
        for scheme, criterion in cases:
            rows = self.fit.flow(scheme, criterion, 0)
            self.assertEqual(
                [(row["method"], row["n_cal"]) for row in rows],
                [("ball", 4000), ("ball", 8000), (f"{scheme}_{criterion}", 4000),
                 (f"{scheme}_{criterion}", 8000)]
            )
            for row in rows[2:]:
                self.assertTrue(0.9 < row["coverage"] < 1.0)
                self.assertTrue(math.isfinite(row["volume"]) and row["volume"] > 0)
                self.assertLess(row["rk4_drift"], 1e-6)
                self.assertAlmostEqual(
                    row["saving_pct"], 100 * (1 - row["volume_over_ball"]), places=9
                )

    def test_ball_reproduces_the_original_pipeline(self):
        # fit_once of the checkout on the same stand-in, written to a scratch
        # folder; Fit then checks its ball against these rows (check_archive).
        real, rr = self.real, self.rr
        saved_out, saved_archived = rr.OUT, real.archived
        with tempfile.TemporaryDirectory() as folder:
            rr.OUT = Path(folder)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    rr.fit_once("roads", 7511, self.data)
                path = Path(folder) / "fits" / "roads_7511.csv"
                with path.open(newline="") as handle:
                    rows = {(int(r["n_cal"]), r["method"]): r
                            for r in csv.DictReader(handle)}
                real.archived = lambda *_: rows
                fit = real.Fit(rr, "roads", 7511, self.data, self.args)
            finally:
                rr.OUT, real.archived = saved_out, saved_archived
        self.assertTrue(fit.in_archive)
        for n in rr.SIZES:
            old = rows[n, "ball"]
            self.assertEqual(fit.ball[n]["cutoff"], float(old["cutoff"]))
            self.assertEqual(float(fit.ball[n]["hit"].mean()), float(old["coverage"]))
            self.assertAlmostEqual(
                fit.ball[n]["coarse"] / float(old["volume"]), 1.0, places=10
            )


@unittest.skipUnless(
    (CHECKOUT / "research" / "python" / "transfer" / "suite.py").is_file(),
    f"no checkout of the Overleaf repository at {CHECKOUT}"
)
class OriginalCodeTest(unittest.TestCase):
    """Side by side with ``research.python.transfer.suite.decoder``."""

    def test_all_decoders_agree(self):
        sys.path.insert(0, str(CHECKOUT))
        from research.python.transfer.suite import decoder
        for name, d, law in all_laws():
            original = decoder(name, d)
            z = sample(2000, d, seed=13)
            y = original.decode(z.numpy())
            scale = 1.0 + np.abs(y)
            checks = {
                "decode": np.abs(law.decode(z).numpy() - y) / scale,
                "encode": np.abs(law.encode(torch.from_numpy(y)).numpy() - z.numpy()),
                "log_cost": np.abs(
                    law.log_cost(z).numpy() - original.log_cost(z.numpy())
                ),
            }
            ours = z.clone().requires_grad_(True)
            theirs = z.clone().requires_grad_(True)
            gradient = torch.autograd.grad(law.log_cost(ours).sum(), ours)[0]
            expected = torch.autograd.grad(
                original.torch_log_cost(theirs).sum(), theirs
            )[0]
            checks["gradient"] = (
                (gradient - expected).abs() / (1.0 + expected.abs())
            ).numpy()
            for label, error in checks.items():
                self.assertLess(float(error.max()), 1e-10, msg=f"{name} d={d} {label}")


if __name__ == "__main__":
    unittest.main()
