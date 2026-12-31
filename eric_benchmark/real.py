"""Train the rearrangement on the real-data transports of the Overleaf code.

    PYTHONPATH=src python eric_benchmark/real.py --tasks roads --download
    PYTHONPATH=src python eric_benchmark/real.py --help

The transports, the observations and the protocol are those of
``research/python/transfer/real_repeated.py``, imported from a checkout of the
Overleaf repository (``--checkout``, or ``RESEARCH_CHECKOUT``, or the folder
``2026_volume_optimal_conformal`` next to this repository):

- ``prepare`` loads a task, removes the least-squares mean and standardizes
  the residuals, with its 8,000 calibration and 4,096 test rows;
- ``FrozenTransport`` fits the six-layer RealNVP decoder ``T`` for one of the
  fit seeds 7511, 13627 and 24943. Its fingerprint is compared with the one of
  the archived results;
- a score is calibrated on the first 4,000 or 8,000 calibration rows, with the
  ``ceil((n + 1) 0.95)``-th smallest score as cutoff, coverage is counted on
  the test rows, and the volume of the region at that cutoff is integrated
  with the same points as in ``real_repeated.py`` and, from dimension 6,
  ``real_integration.py``.

Only the flow is new. The rearrangement ``S`` of this repository is trained
on ``log c_T`` and a response ``y`` gets the score ``G(|S^{-1} T^{-1} y|)``,
where ``G`` is the distribution function of the Gaussian radius. Three
training schemes are compared, with one field and one budget:

``all``   coverage levels uniform on (0, 1), six per step;
``band``  levels uniform on 0.95 plus or minus ``--band``, six per step;
``only``  the level 0.95 alone.

The levels are Gaussian masses of the latent ball. On real data the calibrated
cutoff is not exactly at mass 0.95, because the transport is not exact.

Training a flow needs the transport only. The observations are needed to fit
the transport, whose weights are not distributed, and for the calibration and
test scores. ``--prepare-only --download`` fetches the UCI archives through
the loaders of the Overleaf code, which refuse an archive whose SHA-256 is not
the expected one, and compares the row counts with the archived results.

One CSV file is written per task, fit seed, scheme, criterion and flow seed,
with one row per calibration size for the ball and for the flow. A file that
exists is not computed again.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammainc, gammaincinv, gammaln, ndtri
from scipy.stats import qmc

import run as synthetic
from criteria import CRITERIA
from laws import Law

HERE = Path(__file__).resolve().parent
DEFAULT_CHECKOUT = Path(
    os.environ.get(
        "RESEARCH_CHECKOUT", HERE.parents[1] / "2026_volume_optimal_conformal"
    )
)
SCHEMES = ("all", "band", "only")
TASKS = ("power", "roads", "beijing", "power8", "year", "gas", "power8scale")
FIT_SEEDS = (7511, 13627, 24943)


def original(checkout: Path):
    """Import ``real_repeated`` from a checkout of the Overleaf repository."""
    folder = Path(checkout) / "research" / "python"
    if not (folder / "transfer" / "real_repeated.py").is_file():
        raise SystemExit(
            f"No checkout of the Overleaf repository at {checkout}. Set "
            "RESEARCH_CHECKOUT or pass --checkout."
        )
    # Appended, so that the modules of this folder keep their names.
    for path in (str(folder / "transfer"), str(folder)):
        if path not in sys.path:
            sys.path.append(path)
    import real_repeated
    return real_repeated


class TransportLaw(Law):
    """A fitted ``FrozenTransport`` behind the interface of ``laws.py``."""

    def __init__(self, model, name: str):
        super().__init__(model.d)
        self.model, self.name = model, name

    def decode(self, z):
        return self.model.transform(z)[0] @ self.model.lin.T

    def encode(self, y):
        return self.model.transform(y @ self.model.invlin.T, inverse=True)[0]

    def log_det(self, z):
        return self.model.logscale + self.model.transform(z)[1]


def gaussian_rank(points: np.ndarray) -> np.ndarray:
    """Gaussian mass of the centred ball through each point."""
    return gammainc(points.shape[1] / 2, np.square(points).sum(1) / 2)


def flow_maps(predictor, steps: int, batch: int = 8192):
    """Forward and inverse of the trained flow on NumPy arrays."""
    flow = predictor.rearrangement_flow

    def apply(function, points):
        previous, flow.number_of_steps = flow.number_of_steps, steps
        try:
            with torch.no_grad():
                pieces = [
                    function(torch.zeros(len(piece), 1, dtype=piece.dtype), piece)
                    for piece in torch.as_tensor(points).split(batch)
                ]
        finally:
            flow.number_of_steps = previous
        return torch.cat(pieces).numpy()

    return (
        lambda u: apply(predictor.rearrangement_pushforward, u),
        lambda z: apply(predictor.rearrangement_pullback, z),
    )


def calibrate(scores: np.ndarray, sizes, n_test: int, mass: float) -> dict:
    """Cutoff and test acceptance per calibration size, as in ``fit_once``."""
    result = {}
    for n in sizes:
        index = math.ceil((n + 1) * mass) - 1
        cutoff = float(np.partition(scores[:n], index)[index])
        if not 0 < cutoff < 1:
            raise ArithmeticError(f"Saturated cutoff for n={n}: {cutoff}")
        result[n] = (cutoff, scores[-n_test:] <= cutoff)
    return result


def coarse_points(d: int) -> np.ndarray:
    """The 16 blocks of 512 points of the unit ball of ``volume_samples``."""
    rng = np.random.default_rng([4422, d])
    blocks, width = 16, 512
    direction = rng.normal(size=(blocks * width, d))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    fraction = ((np.arange(width) + rng.random((blocks, width))) / width).ravel()
    return direction * fraction[:, None]**(1 / d)


def sobol_points(d: int, batch: int, power: int) -> np.ndarray:
    """One scrambled Sobol batch of the unit ball of ``real_integration.py``."""
    cube = qmc.Sobol(d + 1, scramble=True, seed=782000 + d * 100 + batch)
    cube = cube.random_base2(power)
    x = ndtri(np.clip(cube[:, :d], 1.e-14, 1 - 1.e-14))
    return x * (cube[:, d]**(1 / d) / np.linalg.norm(x, axis=1))[:, None]


def volume_terms(model, push, unit_points: np.ndarray, cutoff: float) -> np.ndarray:
    """One term per point whose mean is the volume of the region at ``cutoff``.

    The points are uniform on the unit ball. For the ball of Gaussian mass
    ``cutoff`` and a flow ``S``, ``det DS(u) = exp((|S u|^2 - |u|^2) / 2)``.
    ``push`` is ``None`` for the transported ball itself.
    """
    d = model.d
    radius = math.sqrt(2 * gammaincinv(d / 2, cutoff))
    u = unit_points * radius
    z = u if push is None else push(u)
    log_unit = .5 * d * math.log(math.pi) - gammaln(1 + .5 * d)
    return np.exp(
        log_unit + d * math.log(radius) + model.log_cost(z) - model.const -
        .5 * np.square(u).sum(axis=1)
    )


def integrate(model, push, cutoffs: dict, power: int) -> dict:
    """Volume per calibration size as ``(mean, standard error, points)``.

    ``power = 0`` uses the 8,192 points of ``real_repeated.py``. Otherwise
    eight Sobol batches of ``2^power`` points, as in ``real_integration.py``.
    """
    result = {}
    for n, cutoff in cutoffs.items():
        if power:
            batches = np.array([
                volume_terms(model, push, sobol_points(model.d, i, power),
                             cutoff).mean() for i in range(8)
            ])
        else:
            terms = volume_terms(model, push, coarse_points(model.d), cutoff)
            batches = terms.reshape(16, -1).mean(axis=1)
        if not (np.isfinite(batches).all() and batches.mean() > 0):
            raise ArithmeticError("Unstable integral")
        error = batches.std(ddof=1) / math.sqrt(len(batches))
        points = 8 * 2**power if power else 16 * 512
        result[n] = (float(batches.mean()), float(error), points)
    return result


def sobol_power(d: int, method: str, args: argparse.Namespace) -> int:
    """Refined quadrature from dimension 6, with the sizes of the original."""
    if d < 6:
        return 0
    if method == "ball":
        return 17 if d >= 12 else 14
    return args.sobol_power or (14 if d >= 16 else 12)


def archived(checkout: Path, task: str, fit_seed: int) -> dict:
    """Rows of the archived fit, keyed by calibration size and method."""
    path = (
        Path(checkout) / "research" / "results" / "transfer" / "repeated" / "fits" /
        f"{task}_{fit_seed}.csv"
    )
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {(int(r["n_cal"]), r["method"]): r for r in csv.DictReader(handle)}


def training_settings(scheme: str, criterion: str, center: float,
                      args: argparse.Namespace) -> argparse.Namespace:
    """Options of ``run.train`` for one scheme: levels and groups of a step.

    ``center`` is the target level, 0.95.
    """
    settings = argparse.Namespace(**vars(args))
    settings.criterion, settings.levels = criterion, None
    groups = 1 if scheme == "only" else 6
    if args.points % groups:
        raise SystemExit("--points must be a multiple of 6.")
    if scheme == "only":
        settings.levels, settings.mass_range = [center], [center, center]
    elif scheme == "band":
        settings.mass_range = [
            round(center - args.band, 6), round(min(center + args.band, 0.999), 6)
        ]
    else:
        settings.mass_range = [0.0, 1.0]
    settings.batch_size, settings.mc_samples = groups, args.points // groups
    settings.conditions = groups * args.steps_per_epoch
    return settings


class Fit:
    """One task and one fitted transport, shared by all the flows trained on it."""

    def __init__(self, rr, task: str, fit_seed: int, data, args: argparse.Namespace):
        self.rr, self.task, self.fit_seed, self.args = rr, task, fit_seed, args
        train, self.obs, self.groups, self.counts, _, scales = data
        self.model = rr.FrozenTransport(train, fit_seed)
        self.d = self.model.d
        self.law = TransportLaw(self.model, task)
        self.latent = self.model.encode(self.obs)
        error = np.abs(self.model.decode(self.latent) - self.obs).max()
        if error > 1e-6:
            raise ArithmeticError(f"The transport is not inverted: {error}")
        # Volumes of the scaled control are averaged over the test covariates.
        self.factor = (
            float(np.mean(scales[-rr.NTEST:]**self.d)) if task == "power8scale" else 1.0
        )
        self.archive = archived(args.checkout, task, fit_seed)
        self.fingerprint = self.model.fingerprint()
        self.in_archive = bool(self.archive) and (
            self.archive[max(rr.SIZES), "ball"]["transport"] == self.fingerprint
        )
        self.ball = self.measure("ball", gaussian_rank(self.latent), None)
        self.check_archive()

    def measure(self, method: str, scores: np.ndarray, push) -> dict:
        """Cutoff, test acceptance and volume per calibration size."""
        cuts = calibrate(scores, self.rr.SIZES, self.rr.NTEST, self.rr.MASS)
        cutoffs = {n: cut for n, (cut, _) in cuts.items()}
        coarse = integrate(self.model, push, cutoffs, 0)
        power = sobol_power(self.d, method, self.args)
        final = integrate(self.model, push, cutoffs, power) if power else coarse
        return {
            n: dict(
                cutoff=cutoffs[n],
                hit=cuts[n][1],
                coarse=coarse[n][0] * self.factor,
                volume=final[n][0] * self.factor,
                volume_se=final[n][1] * self.factor,
                points=final[n][2],
            )
            for n in cuts
        }

    def check_archive(self) -> None:
        """With the archived transport, the ball must give the archived numbers."""
        if not self.in_archive:
            return
        for n in self.rr.SIZES:
            old = self.archive[n, "ball"]
            np.testing.assert_allclose(
                self.ball[n]["cutoff"], float(old["cutoff"]), atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                self.ball[n]["coarse"], float(old["volume"]), rtol=1e-8
            )
            np.testing.assert_allclose(
                self.ball[n]["hit"].mean(), float(old["coverage"]), atol=1e-12, rtol=0
            )

    def rows(self, method: str, measured: dict, extra: dict) -> list[dict]:
        rr, rows = self.rr, []
        for n in rr.SIZES:
            ball, entry = self.ball[n], measured[n]
            accepted = entry["hit"].astype(float)
            baseline = ball["hit"].astype(float)
            row = dict(
                task=self.task,
                d=self.d,
                fit_seed=self.fit_seed,
                transport=self.fingerprint,
                transport_in_archive=int(self.in_archive),
                n_train=self.counts[0],
                n_cal=n,
                n_test=rr.NTEST,
                p=rr.MASS,
                method=method,
                cutoff=entry["cutoff"],
                coverage=accepted.mean(),
                coverage_se=rr.base.cluster_se(accepted, self.groups),
                coverage_minus_ball_pp=100 * (accepted - baseline).mean(),
                volume=entry["volume"],
                volume_se=entry["volume_se"],
                relative_se=entry["volume_se"] / entry["volume"],
                volume_points=entry["points"],
                volume_coarse=entry["coarse"],
                volume_over_ball=entry["volume"] / ball["volume"],
                saving_pct=100 * (1 - entry["volume"] / ball["volume"]),
            )
            row.update(extra)
            rows.append(row)
        return rows

    def flow(self, scheme: str, criterion: str, seed: int) -> list[dict]:
        """Train one flow and return the rows of the ball and of the flow."""
        args = self.args
        settings = training_settings(scheme, criterion, self.rr.MASS, args)
        predictor, seconds, losses = synthetic.train(
            self.task, self.d, seed, settings, law=self.law
        )
        predictor.eval()
        tag = f"{scheme}_{criterion}"
        if args.save_flows is not None:
            args.save_flows.mkdir(parents=True, exist_ok=True)
            name = f"{self.task}_{self.fit_seed}_{tag}_seed{seed}.pt"
            torch.save(
                predictor.rearrangement_flow.state_dict(), args.save_flows / name
            )
        start = time.perf_counter()
        push, pull = flow_maps(predictor, args.eval_steps)
        scores = gaussian_rank(pull(self.latent))
        # The same scores with twice the Runge-Kutta steps, on 512 rows.
        finer = flow_maps(predictor, 2 * args.eval_steps)[1]
        check = gaussian_rank(finer(self.latent[:512]))
        measured = self.measure(tag, scores, push)
        extra = dict(
            scheme=scheme,
            criterion=criterion,
            flow_seed=seed,
            train_low=settings.mass_range[0],
            train_high=settings.mass_range[1],
            rk4_drift=float(np.abs(check - scores[:512]).max()),
            saturated_fraction=float((scores >= 1).mean()),
            loss_first_epoch=losses[0],
            loss_last_epoch=losses[-1],
            optimiser_steps=args.epochs * args.steps_per_epoch,
            samples_per_step=args.points,
            groups_per_step=settings.batch_size,
            hidden=args.hidden,
            layers=args.layers,
            field=args.field,
            train_steps=args.train_steps,
            eval_steps=args.eval_steps,
            train_seconds=round(seconds, 1),
            evaluation_seconds=round(time.perf_counter() - start, 1),
        )
        blank = {key: "" for key in extra}
        return self.rows("ball", self.ball, blank) + self.rows(tag, measured, extra)


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument(
        "--fit-seeds",
        nargs="+",
        type=int,
        default=FIT_SEEDS,
        help="seeds of the transport fits of the Overleaf code"
    )
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, default=SCHEMES)
    parser.add_argument("--criteria", nargs="+", choices=CRITERIA, default=["mean"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0], help="flow seeds")
    parser.add_argument(
        "--band", type=float, default=0.02, help="half-width of the band"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--points", type=int, default=480, help="points per step")
    parser.add_argument("--learning-rate", type=float, default=5e-3)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--activation", default="tanh")
    parser.add_argument("--field", choices=["standard", "sparse"], default="sparse")
    parser.add_argument("--train-steps", type=int, default=20)
    parser.add_argument("--eval-steps", type=int, default=80)
    parser.add_argument(
        "--sobol-power",
        type=int,
        default=0,
        help="log2 of the points per Sobol batch for the flow volume from "
        "dimension 6; 0 means 14 in dimension 16 and 12 below"
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--checkout", type=Path, default=DEFAULT_CHECKOUT)
    parser.add_argument(
        "--download", action="store_true", help="fetch missing UCI archives"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="load every task once, fetching its archive with --download, "
        "and stop. Do this before running tasks in parallel"
    )
    parser.add_argument("--out", type=Path, default=HERE / "results" / "real" / "runs")
    parser.add_argument("--save-flows", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rr = original(args.checkout)
    torch.set_num_threads(args.threads)
    if args.prepare_only:
        different = 0
        for task in args.tasks:
            data = rr.prepare(task, args.download)
            counts = [int(count) for count in data[3]]
            old = archived(args.checkout, task, FIT_SEEDS[0])
            verdict = "no archived fit to compare with"
            if old:
                row = old[max(rr.SIZES), "ball"]
                expected = [
                    int(row[key])
                    for key in ("n_train", "n_cal_available", "n_test_available")
                ]
                same = counts == expected and int(row["d"]) == data[0].shape[1]
                verdict = "as archived" if same else f"DIFFERENT, archived {expected}"
                different += not same
            print(
                f"{task:12s} d={data[0].shape[1]:<3d} training, calibration and "
                f"test rows available: {counts}  {verdict}",
                flush=True,
            )
        if different:
            raise SystemExit(f"{different} tasks do not have the archived row counts.")
        return
    failures = 0
    for task in args.tasks:
        data = None
        for fit_seed in args.fit_seeds:
            fit = None
            for scheme in args.schemes:
                for criterion in args.criteria:
                    for seed in args.seeds:
                        name = f"{task}_{fit_seed}_{scheme}_{criterion}_seed{seed}"
                        if (args.out / f"{name}.csv").is_file():
                            print(f"kept   {name}", flush=True)
                            continue
                        if data is None:
                            data = rr.prepare(task, args.download)
                        if fit is None:
                            fit = Fit(rr, task, fit_seed, data, args)
                            print(
                                f"{task} {fit_seed} d={fit.d} transport "
                                f"{fit.fingerprint} "
                                f"{'as' if fit.in_archive else 'NOT as'} archived",
                                flush=True,
                            )
                        try:
                            rows = fit.flow(scheme, criterion, seed)
                        except ArithmeticError as error:
                            # A diverged training or an unstable integral: keep
                            # going with the other flows of this transport.
                            failures += 1
                            print(f"FAILED {name}: {error}", flush=True)
                            continue
                        write(args.out / f"{name}.csv", rows)
                        last = rows[-1]
                        print(
                            f"done   {name} n={last['n_cal']}"
                            f" saving {last['saving_pct']:.2f}%"
                            f" (rel. se {100 * last['relative_se']:.1f}%)"
                            f" coverage {100 * last['coverage']:.2f}%"
                            f" [ball {100 * rows[len(rows) // 2 - 1]['coverage']:.2f}%]"
                            f" train {last['train_seconds']:.0f}s"
                            f" evaluation {last['evaluation_seconds']:.0f}s",
                            flush=True,
                        )
    if failures:
        raise SystemExit(f"{failures} flows failed; the others are written.")


if __name__ == "__main__":
    main()
