"""Checks of the potentials, the reference volumes and the volume estimators.

    PYTHONPATH=src python -m unittest discover -s rearrangement_benchmark -v
"""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammainc, gammaincinv
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import reference_volumes as quadrature  # noqa: E402
from evaluate import evaluate  # noqa: E402
from potentials import (  # noqa: E402
    POTENTIALS, SUITES, PotentialTransport, function_table, make_potential
)
from run import build_parser, cases, train  # noqa: E402

DOUBLE = torch.float64
with (HERE / "research_values.json").open() as handle:
    PUBLISHED = json.load(handle)
# One case of every potential, in a small dimension.
SMALL = (
    ("exponentials:sigma=0.25", 4),
    ("exponentials:sigma=1", 3),
    ("funnel:b=0.2", 5),
    ("centre:a=2.5", 4),
    ("grid:p=2,L=8", 3),
    ("grid:p=4,L=16", 5),
    ("gaussian", 3),
    ("lognormal", 4),
    ("curved", 5),
    ("linear", 4),
    ("mixture:s=2.5", 3),
    ("periodic", 4),
    ("seven", 2),
    ("seven", 6),
)


def sample(n, d, seed=0, scale=1.0):
    generator = torch.Generator().manual_seed(seed)
    return scale * torch.randn(n, d, generator=generator, dtype=DOUBLE)


class PotentialTest(unittest.TestCase):

    def test_log_cost_matches_research(self):
        for case in PUBLISHED["log_cost"]:
            potential = make_potential(case["potential"], case["d"])
            found = potential.log_cost_numpy(np.array(case["z"]))
            error = np.abs(found - np.array(case["log_cost"])).max()
            self.assertLess(error, 1e-8, msg=f"{case['potential']} d={case['d']}")

    def test_every_potential_is_checked_against_research(self):
        checked = {
            case["potential"].partition(":")[0]
            for case in PUBLISHED["log_cost"]
        }
        self.assertEqual(checked, set(POTENTIALS))

    def test_gradient_matches_finite_differences(self):
        step = 1e-6
        for spec, d in SMALL:
            potential = make_potential(spec, d)
            z = sample(40, d, seed=1, scale=1.2).requires_grad_(True)
            gradient, = torch.autograd.grad(potential.log_jacobian(z).sum(), z)
            with torch.no_grad():
                for j in range(d):
                    shift = torch.zeros(d, dtype=DOUBLE)
                    shift[j] = step
                    expected = (
                        potential.log_jacobian(z + shift) -
                        potential.log_jacobian(z - shift)
                    ) / (2 * step)
                    error = (gradient[:, j] - expected).abs() / (1 + expected.abs())
                    self.assertLess(float(error.max()), 1e-5, msg=f"{spec} d={d}")

    def test_labels_rebuild_the_potential(self):
        for spec, d in SMALL:
            potential = make_potential(spec, d)
            again = make_potential(potential.label, d)
            self.assertEqual(again.label, potential.label)
            z = sample(5, d)
            self.assertTrue(
                torch.equal(again.log_jacobian(z), potential.log_jacobian(z))
            )

    def test_suites_are_well_formed(self):
        for group, members in SUITES.items():
            for spec, dimensions in members:
                for d in dimensions:
                    self.assertEqual(make_potential(spec, d).group, group)

    def test_single_precision_input_keeps_its_type(self):
        for spec, d in SMALL:
            value = make_potential(spec, d).log_jacobian(sample(3, d).float())
            self.assertEqual(value.dtype, torch.float32, msg=spec)
            self.assertEqual(value.shape, (3, ), msg=spec)

    def test_transport_wrapper_exposes_the_log_jacobian_only(self):
        potential = make_potential("funnel:b=0.2", 3)
        wrapper = PotentialTransport(potential)
        z = sample(4, 3)
        self.assertTrue(
            torch.equal(
                wrapper.log_det(torch.zeros(4, 1), z), potential.log_jacobian(z)
            )
        )
        with self.assertRaises(NotImplementedError):
            wrapper.pushforward(torch.zeros(4, 1), z)


class ReferenceTest(unittest.TestCase):

    def test_published_volumes_of_group_a(self):
        for row in PUBLISHED["references"]:
            ref = make_potential(row["potential"], row["d"]).reference(row["mass"])
            label = f"{row['potential']} d={row['d']}"
            self.assertAlmostEqual(
                ref.log_volume_ball, row["log_volume_ball"], places=6, msg=label
            )
            self.assertAlmostEqual(
                ref.log_volume_opt, row["log_volume_opt"], places=6, msg=label
            )
            self.assertAlmostEqual(ref.cutoff, row["cutoff"], places=5, msg=label)

    def test_published_ratios_of_the_radial_potential(self):
        for row in PUBLISHED["ratios"]:
            ref = make_potential(row["potential"], row["d"]).reference(row["mass"])
            self.assertAlmostEqual(
                ref.ball_over_opt / row["ball_over_opt"], 1.0, places=9, msg=str(row)
            )

    def test_mixture_grid_respects_the_published_bounds(self):
        for row in PUBLISHED["lower_bounds"]:
            potential = make_potential(row["potential"], row["d"])
            ref = potential.reference(row["mass"])
            self.assertGreater(
                ref.ball_over_opt, row["ball_over_opt_lower"], msg=str(row)
            )
            if potential.L >= 16:
                # Separated components: the optimum is 3^p times a d-ball of mass m.
                labelled = potential.p * math.log(3.0) + quadrature.log_ball_volume(
                    potential.d, chi2.ppf(row["mass"], potential.d)
                )
                self.assertAlmostEqual(
                    ref.log_volume_opt, labelled, places=5, msg=str(row)
                )

    def test_closed_forms_match_the_convolution(self):
        for name in ("lognormal", "linear"):
            for d in (2, 8, 32):
                potential = make_potential(name, d)
                ref = potential.reference(0.95)
                count = d if name == "lognormal" else d // 2
                log_ball, log_opt, cutoff = quadrature.convolved(
                    [(potential.coordinate_table(0.95), count)], d, 0.95
                )
                self.assertAlmostEqual(log_ball, ref.log_volume_ball, places=5)
                self.assertAlmostEqual(log_opt, ref.log_volume_opt, places=5)
                self.assertAlmostEqual(cutoff, ref.cutoff, places=5)

    def test_two_coordinate_quadrature_matches_the_convolution(self):
        curved = make_potential("curved", 4)
        line = function_table(curved.log_scale, reach=40.0, step=1.0 / 64.0)
        plane = quadrature.Table(
            energy=np.add.outer(line.energy, line.energy).ravel(),
            half_square=np.add.outer(line.half_square, line.half_square).ravel(),
            probability=np.multiply.outer(line.probability, line.probability).ravel(),
            volume=np.multiply.outer(line.volume, line.volume).ravel(),
            dimension=2,
        )
        for d in (4, 9):
            expected = quadrature.convolved([(line, 2)], d, 0.95)
            found = quadrature.direct(plane, d, 0.95)
            for a, b in zip(found, expected):
                self.assertAlmostEqual(a, b, places=5)

    def test_cutoff_holds_the_nominal_mass(self):
        n = 200_000
        tolerance = 4.5 * math.sqrt(0.95 * 0.05 / n)
        for spec, d in SMALL:
            potential = make_potential(spec, d)
            with torch.no_grad():
                energy = potential(sample(n, d, seed=2))
            mass = float((energy <= potential.reference(0.95).cutoff).double().mean())
            self.assertAlmostEqual(mass, 0.95, delta=tolerance, msg=f"{spec} d={d}")

    def test_minimum_volume_matches_a_gaussian_average(self):
        # V_star = (2 pi)^(d/2) E[exp(H) 1{H <= q}], a bounded integrand.
        for spec, d in SMALL:
            potential = make_potential(spec, d)
            ref = potential.reference(0.95)
            with torch.no_grad():
                energy = potential(sample(400_000, d, seed=3))
            inside = torch.where(energy <= ref.cutoff, energy, -math.inf)
            estimate = float(torch.logsumexp(inside, 0)) - math.log(len(energy))
            estimate += 0.5 * d * quadrature.LOG_2PI
            self.assertAlmostEqual(
                estimate, ref.log_volume_opt, delta=0.02, msg=f"{spec} d={d}"
            )

    def test_ball_is_never_smaller_than_the_minimum(self):
        for spec, d in SMALL:
            ref = make_potential(spec, d).reference(0.95)
            self.assertGreaterEqual(ref.ball_over_opt, 1.0 - 1e-6, msg=spec)
        self.assertAlmostEqual(
            make_potential("gaussian", 7).reference(0.9).ball_over_opt, 1.0, places=12
        )


def identity(u):
    return u


def radial_rank_shift(d, amount):
    """Move every radial Gaussian rank by ``amount`` modulo one: preserves the law."""

    def move(z):
        half = 0.5 * z.square().sum(-1).numpy()
        rank = (gammainc(d / 2, half) + amount) % 1.0
        scale = np.sqrt(gammaincinv(d / 2, rank) / half)
        return z * torch.from_numpy(scale).unsqueeze(-1)

    return move


class EvaluationTest(unittest.TestCase):

    def test_identity_returns_the_ball(self):
        for spec, d in (("lognormal", 2), ("funnel:b=0.5", 3), ("mixture:s=2.5", 2)):
            potential = make_potential(spec, d)
            ref = potential.reference(0.95)
            result = evaluate(identity, identity, potential, ref, 200_000, 200_000)
            self.assertAlmostEqual(
                result.volume_over_opt,
                ref.ball_over_opt,
                delta=5 * result.volume_over_opt_se + 1e-3,
                msg=spec
            )
            self.assertAlmostEqual(
                result.volume_over_opt_inverse,
                ref.ball_over_opt,
                delta=5 * result.volume_over_opt_inverse_se + 1e-3,
                msg=spec
            )
            self.assertAlmostEqual(result.ball_check, 1.0, delta=0.02, msg=spec)
            self.assertAlmostEqual(
                result.gain_pct, 0.0, delta=5 * result.gain_se_pct + 1
            )
            self.assertAlmostEqual(result.achieved_mass, 0.95, delta=0.003)
            self.assertGreater(result.misplaced_mass, 0.001, msg=spec)

    def test_gaussian_null_has_no_gain_to_report(self):
        potential = make_potential("gaussian", 4)
        ref = potential.reference(0.95)
        result = evaluate(identity, identity, potential, ref, 20_000, 20_000)
        self.assertAlmostEqual(result.volume_over_opt, 1.0, places=9)
        self.assertAlmostEqual(result.volume_over_opt_inverse, 1.0, places=9)
        self.assertEqual(result.misplaced_mass, 0.0)
        self.assertTrue(math.isnan(result.gain_pct))

    def test_exact_optimum_of_the_radial_potential(self):
        # Shifting the radial ranks by the left end of the optimal shell maps
        # the ball onto the optimum, with a discontinuous but preserving map.
        d, a = 8, 3.0
        potential = make_potential(f"centre:a={a}", d)
        ref = potential.reference(0.95)
        nu = d / 2
        ranks = np.linspace(0.0, 0.05, 20_001)
        gap = [
            abs(
                float(
                    np.logaddexp(
                        (1 - a) * gammaincinv(nu, t),
                        gammaincinv(nu, t) - a * nu
                    )
                ) - ref.cutoff
            ) for t in ranks
        ]
        left = float(ranks[int(np.argmin(gap))])
        self.assertGreater(left, 0.01)
        result = evaluate(
            radial_rank_shift(d, left), radial_rank_shift(d, -left), potential, ref,
            200_000, 200_000
        )
        self.assertGreater(ref.ball_over_opt, 1.5)
        self.assertAlmostEqual(
            result.volume_over_opt, 1.0, delta=5 * result.volume_over_opt_se + 2e-3
        )
        self.assertAlmostEqual(result.volume_over_opt_inverse, 1.0, delta=2e-3)
        self.assertLess(result.misplaced_mass, 1e-3)
        self.assertGreater(result.gain_pct, 99.0)


class TrainingTest(unittest.TestCase):

    def test_case_selection(self):
        args = build_parser().parse_args(["--cases", "funnel", "--dims", "2", "4"])
        self.assertEqual(cases(args), [("funnel", 2), ("funnel", 4)])
        args = build_parser().parse_args(["--suite", "A"])
        self.assertEqual(len(cases(args)), 9)
        args = build_parser().parse_args(["--suite", "A", "--dims", "2"])
        self.assertEqual(len(cases(args)), 3)

    def test_short_training_run(self):
        args = build_parser().parse_args(
            ["--epochs", "1", "--conditions", "512", "--batch-size", "256"]
        )
        potential = make_potential("funnel:b=0.5", 2)
        predictor, _, _ = train(potential, 0, "band", args)
        predictor.eval()

        def condition(u):
            return torch.zeros(len(u), 1, dtype=u.dtype)

        ref = potential.reference(0.95)
        result = evaluate(
            lambda u: predictor.rearrangement_pushforward(condition(u), u),
            lambda z: predictor.rearrangement_pullback(condition(z), z),
            potential,
            ref,
            20_000,
            20_000,
        )
        self.assertTrue(math.isfinite(result.volume_over_opt))
        self.assertAlmostEqual(result.achieved_mass, 0.95, delta=0.01)
        self.assertAlmostEqual(
            result.volume_over_opt,
            result.volume_over_opt_inverse,
            delta=5 * (result.volume_over_opt_se + result.volume_over_opt_inverse_se) +
            5e-3
        )


if __name__ == "__main__":
    unittest.main()
