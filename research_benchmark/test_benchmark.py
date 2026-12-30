"""Checks of the fixed laws, the reference volumes and the volume estimators.

    PYTHONPATH=src python -m unittest discover -s research_benchmark -v
"""

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import evaluate, forward_ratio, inverse_ratio  # noqa: E402
from laws import LAW_NAMES, FixedTransport, make_law, mixture_energy  # noqa: E402
from references import (
    ball_radius,
    exact_reference,
    log_ball_volume,  # noqa: E402
    other_methods,
    reference
)

DOUBLE = torch.float64
TABLE_DIMENSIONS = (2, 4, 8, 16, 32, 64)


def sample(n, d, seed=0, scale=1.3):
    generator = torch.Generator().manual_seed(seed)
    return scale * torch.randn(n, d, generator=generator, dtype=DOUBLE)


def dimensions(name):
    return (2, 6) if name in ("linear", "periodic") else (2, 5, 6)


class LawTest(unittest.TestCase):

    def test_round_trip(self):
        for name in LAW_NAMES:
            for d in dimensions(name):
                law, z = make_law(name, d), sample(500, d)
                error = (law.encode(law.decode(z)) - z).abs().max()
                self.assertLess(float(error), 1e-9, msg=f"{name} d={d}")

    def test_log_det_matches_autograd_jacobian(self):
        for name in LAW_NAMES:
            for d in dimensions(name):
                law = make_law(name, d)
                for z in sample(4, d, seed=1):
                    jacobian = torch.autograd.functional.jacobian(
                        lambda v: law.decode(v[None])[0], z
                    )
                    expected = torch.linalg.slogdet(jacobian)[1]
                    found = law.log_det(z[None])[0]
                    self.assertAlmostEqual(
                        float(found), float(expected), places=8, msg=f"{name} d={d}"
                    )

    def test_log_det_gradient_matches_finite_differences(self):
        step = 1e-6
        for name in LAW_NAMES:
            d = 4
            law = make_law(name, d)
            z = sample(16, d, seed=2).requires_grad_(True)
            gradient = torch.autograd.grad(law.log_det(z).sum(), z)[0]
            for j in range(d):
                shift = torch.zeros(d, dtype=DOUBLE)
                shift[j] = step
                numeric = (
                    law.log_det(z.detach() + shift) - law.log_det(z.detach() - shift)
                ) / (2 * step)
                self.assertLess(
                    float((gradient[:, j] - numeric).abs().max()),
                    1e-6,
                    msg=f"{name} coordinate {j}"
                )

    def test_log_cost_is_minus_log_density(self):
        d = 3
        z = sample(200, d, seed=3)
        # Two modes: density f_1(y_1) times a standard normal in the others.
        law = make_law("mixture", d)
        y = law.decode(z)
        expected = (
            mixture_energy(y[:, 0]) + 0.5 * y[:, 1:].square().sum(-1) +
            0.5 * d * math.log(2 * math.pi)
        )
        self.assertLess(float((law.log_cost(z) - expected).abs().max()), 1e-9)
        # Lognormal product: log y_j is normal with standard deviation a.
        law = make_law("lognormal", d)
        y = law.decode(z)
        log_y = torch.log(y)
        expected = (
            0.5 * (log_y / law.a).square().sum(-1) + log_y.sum(-1) +
            d * math.log(law.a) + 0.5 * d * math.log(2 * math.pi)
        )
        self.assertLess(float((law.log_cost(z) - expected).abs().max()), 1e-9)

    def test_float32_inputs_keep_their_dtype(self):
        z = torch.randn(64, 4)
        for name in LAW_NAMES:
            law = make_law(name, 4)
            self.assertEqual(law.decode(z).dtype, torch.float32, msg=name)
            self.assertEqual(law.encode(law.decode(z)).dtype, torch.float32, msg=name)
            self.assertEqual(law.log_det(z).dtype, torch.float32, msg=name)

    def test_transport_wrapper_follows_the_predictor_interface(self):
        transport = FixedTransport(make_law("bend", 4))
        u, x = sample(32, 4), torch.zeros(32, 1, dtype=DOUBLE)
        y = transport.pushforward(x=x, u=u)
        self.assertLess(float((transport.pullback(x=x, y=y) - u).abs().max()), 1e-9)
        self.assertEqual(transport.log_det(x=x, u=u, ode_steps=3).shape, (32, ))
        self.assertEqual((transport.x_dim, transport.y_dim), (1, 4))


class ReferenceTest(unittest.TestCase):

    def test_gaussian_ball_is_optimal(self):
        ref = reference("gaussian", 5)
        self.assertEqual(ref.log_volume_ball, ref.log_volume_opt)
        expected = log_ball_volume(5, ball_radius(5, 0.95)**2)
        self.assertAlmostEqual(ref.log_volume_ball, expected, places=12)

    def test_optimum_never_exceeds_the_ball(self):
        for name in LAW_NAMES:
            for d in TABLE_DIMENSIONS:
                ref = reference(name, d)
                self.assertLessEqual(
                    ref.log_volume_opt,
                    ref.log_volume_ball + 1e-12,
                    msg=f"{name} d={d}"
                )

    def test_values_of_the_research_benchmark(self):
        # Deterministic values of research/python/targets.py and of
        # research/results/{optimum/controls,stress}.csv, natural logs.
        expected = {
            ("lognormal", 2): (4.17731736, 3.55898097),
            ("mixture", 2): (3.64772290, 3.55886814),
            ("linear", 2): (3.281995, 3.073901),
            ("linear", 64): (105.591850, 98.640107),
        }
        for (name, d), (ball, opt) in expected.items():
            ref = exact_reference(name, d)
            self.assertAlmostEqual(ref.log_volume_ball, ball, places=5, msg=name)
            self.assertAlmostEqual(ref.log_volume_opt, opt, places=5, msg=name)
        for d, opt in ((8, 12.94853072), (64, 97.29931548)):
            self.assertAlmostEqual(
                exact_reference("mixture", d).log_volume_opt, opt, places=6
            )

    def test_ball_volume_agrees_with_uniform_sampling(self):
        for name, d in (
            ("lognormal", 4), ("linear", 4), ("mixture", 3), ("bend", 4),
            ("periodic", 2)
        ):
            law, ref = make_law(name, d), reference(name, d)
            estimate, log_volume = forward_ratio(
                lambda u: u, law, 0.95, 400_000, seed=5
            )
            self.assertEqual(estimate.ratio, 1.0)
            # Relative Monte Carlo error from the effective sample size.
            tolerance = 5.0 / math.sqrt(estimate.effective_sample_size)
            self.assertLess(
                abs(log_volume - ref.log_volume_ball), tolerance, msg=f"{name} d={d}"
            )

    def test_tables_cover_the_benchmark_grid(self):
        for name in ("bend", "periodic"):
            for d in TABLE_DIMENSIONS:
                self.assertEqual(reference(name, d).d, d)
        self.assertTrue(
            any(row["method"] == "shell_80" for row in other_methods("mixture", 2))
        )


def shift_first_coordinate(amount):
    """A Gaussian-preserving bijection that changes radii, and its inverse."""

    def move(u, sign):
        probability = (torch.special.ndtr(u[:, 0]) + sign * amount) % 1.0
        probability = probability.clamp(1e-15, 1 - 1e-15)
        return torch.cat([torch.special.ndtri(probability)[:, None], u[:, 1:]], dim=1)

    return (lambda u: move(u, 1.0)), (lambda z: move(z, -1.0))


class EstimatorTest(unittest.TestCase):

    def test_identity_recovers_nothing(self):
        law, ref = make_law("bend", 4), reference("bend", 4)
        result = evaluate(
            lambda u: u,
            lambda z: z,
            law,
            ref,
            n_forward=50_000,
            n_inverse=50_000,
            seed=1
        )
        self.assertEqual(result.forward.ratio, 1.0)
        self.assertEqual(result.inverse.ratio, 1.0)
        self.assertEqual(result.recovered_pct, 0.0)
        self.assertLess(abs(result.achieved_mass - 0.95), 5 * result.achieved_mass_se)
        self.assertAlmostEqual(result.ratio_to_opt, ref.ball_over_opt, places=12)

    def test_forward_and_inverse_estimators_agree_on_an_exact_map(self):
        law = make_law("lognormal", 2)
        push, pull = shift_first_coordinate(0.2)
        probe = sample(1000, 2, seed=4)
        self.assertLess(float((pull(push(probe)) - probe).abs().max()), 1e-8)
        forward, _ = forward_ratio(push, law, 0.95, 400_000, seed=2)
        inverse, mass, mass_se = inverse_ratio(pull, law, 0.95, 400_000, seed=3)
        self.assertLess(abs(mass - 0.95), 5 * mass_se)
        combined = math.hypot(forward.standard_error, inverse.standard_error)
        self.assertLess(abs(forward.ratio - inverse.ratio), 5 * combined)
        self.assertGreater(abs(forward.ratio - 1.0), 0.05)


class TrainingSmokeTest(unittest.TestCase):

    def test_one_short_run_end_to_end(self):
        from run import build_parser, run

        args = build_parser().parse_args(
            [
                "--epochs",
                "1",
                "--conditions",
                "64",
                "--batch-size",
                "32",
                "--mc-samples",
                "1",
                "--train-steps",
                "4",
                "--eval-steps",
                "8",
                "--hidden",
                "8",
                "--n-forward",
                "4000",
                "--n-inverse",
                "4000",
            ]
        )
        rows = run("bend", 2, seed=0, args=args)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertTrue(math.isfinite(row["recovered_pct"]))
        self.assertGreater(row["ratio_forward"], 0.0)
        self.assertLess(abs(row["achieved_mass"] - 0.95), 0.03)
        self.assertEqual(row["optimiser_steps"], 2)


if __name__ == "__main__":
    unittest.main()
