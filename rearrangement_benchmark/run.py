"""Fit the Gaussian-preserving rearrangement to test potentials.

    export PYTHONPATH=src
    python rearrangement_benchmark/run.py --cases funnel exponentials:sigma=0.25 \\
        --dims 2 4
    python rearrangement_benchmark/run.py --suite A --levels only band all
    python rearrangement_benchmark/run.py --list

For every potential, dimension, training range and seed this trains one
rearrangement ``S`` with ``RearrangedTransportTrainer`` and measures the region
``S(B)`` at the evaluated mass: its volume over the exact minimum, the share of
the available gain, the Gaussian mass of ``S(B)`` and the mass that it leaves
outside the optimal region. Rows are appended to a CSV file; ``report.py``
prints them.

``--levels`` sets the training masses: ``only`` trains at the evaluated mass
alone, ``band`` uniformly within ``--band`` of it, ``all`` uniformly on
``(0, 1)``. The other defaults are the settings of
``notebooks/sandbox/study_exponential_gaussian_convolution.ipynb``.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from configs.predictors.rearranged_transport import RearrangedTransportPredictorConfig
from configs.trainers.rearranged_transport import RearrangedTransportTrainerConfig
from predictors.rearranged_transport import RearrangedTransportPredictor
from trainers.rearranged_transport import RearrangedTransportTrainer

from evaluate import evaluate
from potentials import SUITES, PotentialTransport, make_potential

HERE = Path(__file__).resolve().parent
LEVELS = ("only", "band", "all")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[],
        metavar="NAME[:KEY=VALUE,...]",
        help="potentials, for example funnel:b=0.2 or grid:p=4,L=16"
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        choices=sorted(SUITES),
        default=[],
        help="groups of research/ cases, each with the dimensions of its tables"
    )
    parser.add_argument(
        "--dims",
        nargs="+",
        type=int,
        default=None,
        help="dimensions (default 2 for --cases, the published ones for --suite)"
    )
    parser.add_argument("--list", action="store_true", help="print the cases and stop")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--mass", type=float, default=0.95, help="evaluated mass")
    parser.add_argument(
        "--levels", nargs="+", choices=LEVELS, default=["all"], help="training masses"
    )
    parser.add_argument(
        "--band", type=float, default=0.02, help="half width of the band of levels"
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument(
        "--conditions",
        type=int,
        default=10_000,
        help="dummy conditions per epoch (sets the number of steps)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="conditions per update (default 1024 // d, at least 32)"
    )
    parser.add_argument("--mc-samples", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-3)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--activation", default="tanh")
    parser.add_argument(
        "--field",
        choices=["standard", "sparse"],
        default="sparse",
        help="dense skew matrix, or the sparse band of the paper"
    )
    parser.add_argument(
        "--train-steps", type=int, default=20, help="RK4 steps in training"
    )
    parser.add_argument(
        "--eval-steps", type=int, default=80, help="RK4 steps in evaluation"
    )
    parser.add_argument("--n-forward", type=int, default=100_000)
    parser.add_argument("--n-inverse", type=int, default=50_000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--tag", default="", help="extra label stored with every row")
    parser.add_argument(
        "--out", type=Path, default=HERE / "results" / "rearrangement.csv"
    )
    parser.add_argument(
        "--save-flows",
        type=Path,
        default=None,
        help="folder in which to keep the trained flow weights"
    )
    return parser


def cases(args: argparse.Namespace) -> list[tuple[str, int]]:
    """Expand ``--cases`` and ``--suite`` into (potential, dimension) pairs."""
    selected = [(spec, d) for spec in args.cases for d in (args.dims or [2])]
    for group in args.suite:
        for spec, dimensions in SUITES[group]:
            selected.extend((spec, d) for d in (args.dims or dimensions))
    return selected


def mass_range(level: str, mass: float, band: float) -> tuple[float, float]:
    if level == "only":
        return mass, mass
    if level == "band":
        return max(mass - band, 0.0), min(mass + band, 1.0)
    return 0.0, 1.0


def train(potential, seed: int, level: str, args: argparse.Namespace):
    """Return the trained predictor, its training time and its batch size."""
    torch.manual_seed(seed)
    batch_size = args.batch_size or max(32, 1024 // potential.d)
    predictor = RearrangedTransportPredictor(
        RearrangedTransportPredictorConfig(
            x_dim=1,
            y_dim=potential.d,
            hidden_dimension=args.hidden,
            number_of_hidden_layers=args.layers,
            activation=args.activation,
            activation_power=1.0,
            vector_field_implementation=args.field,
            number_of_steps=args.train_steps,
            seed=seed,
            dtype="float64",
        ),
        transport_predictor=PotentialTransport(potential),
    )
    trainer = RearrangedTransportTrainer(
        RearrangedTransportTrainerConfig(
            epochs=args.epochs,
            mc_samples_per_x=args.mc_samples,
            coverage_mass_range=mass_range(level, args.mass, args.band),
            learning_rate=args.learning_rate,
            verbose=False,
        )
    )
    # A potential does not depend on a covariate: the loader only sets the
    # batch size and the number of optimisation steps.
    conditions = torch.zeros(args.conditions, 1)
    loader = DataLoader(TensorDataset(conditions, conditions), batch_size=batch_size)
    start = time.perf_counter()
    trainer.fit(predictor, loader)
    return predictor, time.perf_counter() - start, batch_size


def run(spec: str, d: int, seed: int, level: str, args: argparse.Namespace) -> dict:
    """Train once and return the row of the evaluated mass."""
    potential = make_potential(spec, d)
    ref = potential.reference(args.mass)
    predictor, seconds, batch_size = train(potential, seed, level, args)
    predictor.eval()
    predictor.rearrangement_flow.number_of_steps = args.eval_steps
    tag = level if not args.tag else f"{level}_{args.tag}"
    if args.save_flows is not None:
        args.save_flows.mkdir(parents=True, exist_ok=True)
        name = f"{potential.label}_d{d}_{tag}_seed{seed}.pt".replace(":", "_")
        torch.save(predictor.rearrangement_flow.state_dict(), args.save_flows / name)

    def condition(u: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(u), 1, dtype=u.dtype)

    result = evaluate(
        push=lambda u: predictor.rearrangement_pushforward(condition(u), u),
        pull=lambda z: predictor.rearrangement_pullback(condition(z), z),
        potential=potential,
        ref=ref,
        n_forward=args.n_forward,
        n_inverse=args.n_inverse,
        seed=10_000 + seed,
    )
    low, high = mass_range(level, args.mass, args.band)
    row = {
        "potential": potential.label,
        "group": potential.group,
        "d": d,
        "seed": seed,
        "levels": level,
        "tag": tag,
    }
    row.update(result.as_row())
    row.update(
        {
            "ball_over_opt": ref.ball_over_opt,
            "cutoff": ref.cutoff,
            "train_low": low,
            "train_high": high,
            "parameters":
            sum(p.numel() for p in predictor.rearrangement_flow.parameters()),
            "optimiser_steps": args.epochs * -(-args.conditions // batch_size),
            "samples_per_step": batch_size * args.mc_samples,
            "hidden": args.hidden,
            "layers": args.layers,
            "field": args.field,
            "train_steps": args.train_steps,
            "eval_steps": args.eval_steps,
            "n_forward": args.n_forward,
            "n_inverse": args.n_inverse,
            "train_seconds": round(seconds, 1),
        }
    )
    return row


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = build_parser().parse_args()
    torch.set_num_threads(args.threads)
    selected = cases(args)
    if args.list or not selected:
        for group, members in SUITES.items():
            for spec, dimensions in members:
                print(f"{group}  {spec:26s} d = {', '.join(map(str, dimensions))}")
        return
    for spec, d in selected:
        for level in args.levels:
            for seed in args.seeds:
                row = run(spec, d, seed, level, args)
                append(args.out, row)
                print(
                    f"{row['potential']:24s} d={d:<3d} {level:4s} seed={seed} "
                    f"volume/min {row['volume_over_opt']:.4g} "
                    f"(se {row['volume_over_opt_se']:.2g}, "
                    f"inverse {row['volume_over_opt_inverse']:.4g}) "
                    f"[ball {row['ball_over_opt']:.4g}, "
                    f"check {row['ball_check']:.2f}] "
                    f"gain {row['gain_pct']:.1f}% "
                    f"mass {100 * row['achieved_mass']:.2f}% "
                    f"misplaced {100 * row['misplaced_mass']:.2f}% "
                    f"train {row['train_seconds']:.0f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
