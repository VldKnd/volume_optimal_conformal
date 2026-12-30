"""Train the Gaussian-preserving rearrangement on the fixed-transport benchmark.

    PYTHONPATH=src python research_benchmark/run.py --laws bend mixture --dims 2 4
    PYTHONPATH=src python research_benchmark/run.py --help

For every law, dimension and seed this freezes the exact transport ``T``,
trains one rearrangement ``S`` with ``RearrangedTransportTrainer`` (one map for
all coverage levels by default), and measures the region ``T(S(B))`` at 95%:
its volume relative to the transported ball and to the minimum, the share of
the attainable gain recovered, and the Gaussian mass of ``S(B)`` as a check of
the ODE solve. Rows are appended to a CSV file. Use ``report.py`` to print
them next to the methods of the ``research/`` benchmark.

The defaults are the settings of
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
from laws import LAW_NAMES, FixedTransport, make_law
from references import reference

HERE = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--laws",
        nargs="+",
        choices=LAW_NAMES,
        default=["lognormal", "bend", "mixture", "linear", "periodic"]
    )
    parser.add_argument("--dims", nargs="+", type=int, default=[2])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--masses",
        nargs="+",
        type=float,
        default=[0.95],
        help="evaluated coverage levels (one row each)"
    )
    parser.add_argument(
        "--mass-range",
        nargs=2,
        type=float,
        default=[0.0, 1.0],
        metavar=("LOW", "HIGH"),
        help="training coverage levels, uniform on this interval"
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument(
        "--conditions",
        type=int,
        default=10_000,
        help="dummy conditions per epoch (sets the number of steps)"
    )
    parser.add_argument("--batch-size", type=int, default=512)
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
    return parser


def train(law_name: str, d: int, seed: int, args: argparse.Namespace):
    """Return the trained predictor and its training time in seconds."""
    torch.manual_seed(seed)
    transport = FixedTransport(make_law(law_name, d))
    predictor = RearrangedTransportPredictor(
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
    trainer = RearrangedTransportTrainer(
        RearrangedTransportTrainerConfig(
            epochs=args.epochs,
            mc_samples_per_x=args.mc_samples,
            coverage_mass_range=tuple(args.mass_range),
            learning_rate=args.learning_rate,
            verbose=False,
        )
    )
    # The laws do not depend on a covariate: the loader only sets the batch
    # size and the number of optimisation steps.
    conditions = torch.zeros(args.conditions, 1)
    loader = DataLoader(
        TensorDataset(conditions, conditions), batch_size=args.batch_size
    )
    start = time.perf_counter()
    trainer.fit(predictor, loader)
    return predictor, time.perf_counter() - start


def run(law_name: str, d: int, seed: int, args: argparse.Namespace) -> list[dict]:
    """Train once, then return one row per evaluated coverage level."""
    references = {}
    for mass in args.masses:
        try:
            references[mass] = reference(law_name, d, mass)
        except KeyError as missing:
            print(f"Skipping mass {mass}: {missing.args[0]}", flush=True)
    if not references:
        return []
    predictor, seconds = train(law_name, d, seed, args)
    predictor.eval()
    predictor.rearrangement_flow.number_of_steps = args.eval_steps
    if args.save_flows is not None:
        args.save_flows.mkdir(parents=True, exist_ok=True)
        torch.save(
            predictor.rearrangement_flow.state_dict(),
            args.save_flows / f"{law_name}_d{d}_{args.tag}_seed{seed}.pt"
        )

    def condition(u: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(u), 1, dtype=u.dtype)

    parameters = sum(p.numel() for p in predictor.rearrangement_flow.parameters())
    steps = args.epochs * -(-args.conditions // args.batch_size)
    rows = []
    for mass, ref in references.items():
        result = evaluate(
            push=lambda u: predictor.rearrangement_pushforward(condition(u), u),
            pull=lambda z: predictor.rearrangement_pullback(condition(z), z),
            law=predictor.transport_predictor.law,
            ref=ref,
            n_forward=args.n_forward,
            n_inverse=args.n_inverse,
            seed=10_000 + seed,
        )
        row = {"law": law_name, "d": d, "seed": seed, "tag": args.tag}
        row.update(result.as_row())
        row.update(
            {
                "ball_over_opt": ref.ball_over_opt,
                "train_low": args.mass_range[0],
                "train_high": args.mass_range[1],
                "parameters": parameters,
                "optimiser_steps": steps,
                "samples_per_step": args.batch_size * args.mc_samples,
                "hidden": args.hidden,
                "layers": args.layers,
                "field": args.field,
                "train_steps": args.train_steps,
                "eval_steps": args.eval_steps,
                "train_seconds": round(seconds, 1),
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
                        f"{law_name:9s} d={d:<3d} seed={seed} mass {row['mass']:.2f} "
                        f"recovered {row['recovered_pct']:6.1f}% "
                        f"(se {row['recovered_se_pct']:.1f}) "
                        f"volume/min {row['ratio_to_opt']:.4f} "
                        f"[ball {row['ball_over_opt']:.4f}] "
                        f"inverse check {row['ratio_inverse']:.4f} "
                        f"vs {row['ratio_forward']:.4f} "
                        f"achieved mass {100 * row['achieved_mass']:.2f}% "
                        f"train {row['train_seconds']:.0f}s",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
