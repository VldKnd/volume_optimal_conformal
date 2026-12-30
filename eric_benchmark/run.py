"""Train the Gaussian-preserving rearrangement on Eric's five fixed transports.

    PYTHONPATH=src python eric_benchmark/run.py --laws clusters dense --dims 8 16
    PYTHONPATH=src python eric_benchmark/run.py --help

For every law, dimension and seed this freezes the exact transport ``T``,
trains one rearrangement ``S`` with ``RearrangedTransportTrainer`` (one map for
all coverage levels by default), and measures the region ``T(S(B))`` at 95%,
at the nominal cutoff and after calibration with 4,000 and 64,000 points: its
coverage, its volume relative to the transported ball and to the minimum, and
the share of the attainable gain recovered. One row per cutoff is appended to
a CSV file. Use ``report.py`` to print the rows next to the methods of the
Overleaf code.

The settings are those of ``research_benchmark/run.py``, except the batch
size, which defaults to ``1024 // d`` covariates so that the memory of a step
does not grow with the dimension.

``--criterion`` and ``--levels`` set what is minimised and at which coverage
levels (see ``criteria.py``). A step holds ``--batch-size`` groups of
``--mc-samples`` points, and each group has one level:

    # 95% only, logarithm of the estimated volume, 1,000 steps of 480 points
    PYTHONPATH=src python eric_benchmark/run.py --laws clusters --dims 8 \\
        --criterion logvolume --levels 0.95 --epochs 10 --conditions 100 \\
        --batch-size 1 --mc-samples 480 --tag only95_logvolume

``grid.sh`` runs the comparison of the two criteria and of the training levels
with a common budget.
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

from criteria import CRITERIA, CriterionTrainer
from evaluate import evaluate
from laws import LAW_NAMES, FixedTransport, make_law

HERE = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--laws", nargs="+", choices=LAW_NAMES, default=LAW_NAMES)
    parser.add_argument("--dims", nargs="+", type=int, default=[8])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--mass", type=float, default=0.95, help="evaluated coverage level"
    )
    parser.add_argument(
        "--calibrations",
        nargs="+",
        type=int,
        default=[0, 4000, 64000],
        help="calibration sizes of the evaluated cutoff; 0 is the nominal one"
    )
    parser.add_argument(
        "--mass-range",
        nargs=2,
        type=float,
        default=[0.0, 1.0],
        metavar=("LOW", "HIGH"),
        help="training coverage levels, uniform on this interval"
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        type=float,
        default=None,
        help="fixed training coverage levels, given to the groups of every step "
        "in turn; replaces --mass-range"
    )
    parser.add_argument(
        "--criterion",
        choices=CRITERIA,
        default="mean",
        help="mean of the log costs, or logarithm of the estimated volume of "
        "each group"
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
        default=0,
        help="conditions per step; 0 means 1024 // d"
    )
    parser.add_argument(
        "--mc-samples", type=int, default=4, help="points per condition (group)"
    )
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
    parser.add_argument("--n-forward", type=int, default=200_000)
    parser.add_argument("--n-inverse", type=int, default=100_000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--tag", default="default", help="label stored with every row")
    parser.add_argument(
        "--out", type=Path, default=HERE / "results" / "rearrangement.csv"
    )
    parser.add_argument(
        "--save-flows",
        type=Path,
        default=None,
        help="folder in which to keep the trained flow weights"
    )
    parser.add_argument(
        "--load-flows",
        type=Path,
        default=None,
        help="folder of saved flow weights: evaluate them instead of training. "
        "The network options and --tag must be those of the saved run"
    )
    parser.add_argument(
        "--evaluation-seed",
        type=int,
        default=10_000,
        help="offset of the evaluation draws; change it for independent draws"
    )
    return parser


def flow_file(law_name: str, d: int, seed: int, tag: str) -> str:
    return f"{law_name}_d{d}_{tag}_seed{seed}.pt"


def batch_size(d: int, args: argparse.Namespace) -> int:
    return args.batch_size or max(1, 1024 // d)


def build(law_name: str, d: int, seed: int, args: argparse.Namespace, law=None):
    """Return the untrained predictor: the fixed law and an identity flow.

    ``law`` replaces ``make_law(law_name, d)``, for a transport that is not
    one of the five laws (see ``real.py``).
    """
    torch.manual_seed(seed)
    transport = FixedTransport(law if law is not None else make_law(law_name, d))
    return RearrangedTransportPredictor(
        RearrangedTransportPredictorConfig(
            x_dim=1,
            y_dim=d,
            hidden_dimension=args.hidden,
            number_of_hidden_layers=args.layers,
            activation=args.activation,
            activation_power=1.0,
            vector_field_implementation=args.field,
            number_of_steps=args.train_steps,
            seed=seed,
            dtype="float64",
        ),
        transport_predictor=transport,
    )


def check_levels(d: int, args: argparse.Namespace) -> None:
    """Every step must hold each fixed level the same number of times."""
    if args.levels is None:
        return
    size, count = batch_size(d, args), len(args.levels)
    if size % count or args.conditions % size:
        raise SystemExit(
            f"With --levels, --batch-size ({size}) must be a multiple of the "
            f"number of levels ({count}) and --conditions ({args.conditions}) a "
            "multiple of --batch-size."
        )


def train(law_name: str, d: int, seed: int, args: argparse.Namespace, law=None):
    """Return the trained predictor, its training time and its epoch losses."""
    check_levels(d, args)
    predictor = build(law_name, d, seed, args, law=law)
    trainer = CriterionTrainer(
        RearrangedTransportTrainerConfig(
            epochs=args.epochs,
            mc_samples_per_x=args.mc_samples,
            coverage_mass_range=tuple(args.mass_range),
            learning_rate=args.learning_rate,
            verbose=False,
        ),
        criterion=args.criterion,
        levels=args.levels,
    )
    # The laws do not depend on a covariate: the loader only sets the batch
    # size and the number of optimisation steps.
    conditions = torch.zeros(args.conditions, 1)
    loader = DataLoader(
        TensorDataset(conditions, conditions), batch_size=batch_size(d, args)
    )
    start = time.perf_counter()
    trainer.fit(predictor, loader)
    losses = [epoch["loss"] for epoch in trainer.training_history]
    return predictor, time.perf_counter() - start, losses


def run(law_name: str, d: int, seed: int, args: argparse.Namespace) -> list[dict]:
    """Train once, then return one row per evaluated cutoff."""
    name = flow_file(law_name, d, seed, args.tag)
    if args.load_flows is None:
        predictor, seconds, losses = train(law_name, d, seed, args)
    else:
        predictor, seconds = build(law_name, d, seed, args), float("nan")
        losses = [float("nan")]
        predictor.rearrangement_flow.load_state_dict(
            torch.load(args.load_flows / name, weights_only=True)
        )
    predictor.eval()
    predictor.rearrangement_flow.number_of_steps = args.eval_steps
    if args.save_flows is not None:
        args.save_flows.mkdir(parents=True, exist_ok=True)
        torch.save(predictor.rearrangement_flow.state_dict(), args.save_flows / name)

    def condition(u: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(u), 1, dtype=u.dtype)

    start = time.perf_counter()
    evaluations = evaluate(
        push=lambda u: predictor.rearrangement_pushforward(condition(u), u),
        pull=lambda z: predictor.rearrangement_pullback(condition(z), z),
        law=predictor.transport_predictor.law,
        mass=args.mass,
        calibrations=tuple(args.calibrations),
        n_forward=args.n_forward,
        n_inverse=args.n_inverse,
        seed=args.evaluation_seed + seed,
    )
    evaluation_seconds = time.perf_counter() - start
    parameters = sum(p.numel() for p in predictor.rearrangement_flow.parameters())
    size = batch_size(d, args)
    levels = args.levels or args.mass_range
    rows = []
    for evaluation in evaluations:
        row = {"law": law_name, "d": d, "seed": seed, "tag": args.tag}
        row.update(evaluation.as_row())
        row.update(
            {
                "criterion": args.criterion,
                "train_levels": " ".join(f"{level:g}" for level in args.levels or ()),
                "train_low": min(levels),
                "train_high": max(levels),
                "loss_first_epoch": losses[0],
                "loss_last_epoch": losses[-1],
                "parameters": parameters,
                "optimiser_steps": args.epochs * -(-args.conditions // size),
                "samples_per_step": size * args.mc_samples,
                "groups_per_step": size,
                "hidden": args.hidden,
                "layers": args.layers,
                "field": args.field,
                "train_steps": args.train_steps,
                "eval_steps": args.eval_steps,
                "train_seconds": round(seconds, 1),
                "evaluation_seconds": round(evaluation_seconds, 1),
            }
        )
        rows.append(row)
    return rows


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
    for d in args.dims:
        for law_name in args.laws:
            for seed in args.seeds:
                for row in run(law_name, d, seed, args):
                    append(args.out, row)
                    print(
                        f"{law_name:9s} d={d:<3d} seed={seed} n_cal={row['n_cal']:<6d}"
                        f" coverage {100 * row['coverage']:.2f}%"
                        f" (target {100 * row['target_coverage']:.2f})"
                        f" volume/min {row['ours_over_min']:.4f}"
                        f" [ball {row['ball_over_min']:.4f}]"
                        f" recovered {row['recovered_pct']:6.1f}%"
                        f" (se {row['recovered_se_pct']:.1f})"
                        f" inverse check {row['ratio_inverse']:.4f}"
                        f" vs {row['ratio_forward']:.4f}"
                        f" ball check {row['ball_check']:.4f}"
                        f" train {row['train_seconds']:.0f}s"
                        f" evaluation {row['evaluation_seconds']:.0f}s",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
