"""Rebuild the two reference tables from the ``research/`` folder of the Overleaf repo.

    PYTHONPATH=src python research_benchmark/build_reference.py \
        --research ../2026_volume_optimal_conformal/research

``reference_values.csv``   ball and minimum volumes at 95% for the laws without
                           a closed form here (``bend`` and ``periodic``).
``reference_methods.csv``  results of the methods of that benchmark at 95%:
                           its two neural flows and its shell permutations.

The minimum volumes are copied from its deterministic oracle tables. The ball
volume of ``bend`` is not tabulated there outside dimension two, so it is
estimated here by uniform sampling of the ball (relative error in the
provenance column). Nothing in the benchmark itself depends on this script;
it only documents where the stored numbers come from.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import torch

from evaluate import sample_uniform_ball
from laws import make_law
from references import (
    METHODS_FILE, VALUES_FILE, ball_radius, exact_reference, log_ball_volume
)

MASS = 0.95
DIMENSIONS = (2, 4, 8, 16, 32, 64)
METHOD_NAMES = {
    "ball": "ball",
    "identity": "ball",
    "shared": "flow_fixed",
    "nested": "flow_variable",
    "start_zero": "flow_departure"
}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def method_name(raw: str) -> str:
    return METHOD_NAMES.get(raw, raw)


def bend_ball(d: int, n: int = 16_000_000, chunk: int = 250_000) -> tuple[float, float]:
    """Log volume of the transported ball and its relative standard error."""
    law, radius = make_law("bend", d), ball_radius(d, MASS)
    generator = torch.Generator().manual_seed(20261229 + d)
    total, squares = 0.0, 0.0
    for _ in range(n // chunk):
        u = sample_uniform_ball(chunk, d, radius, generator, torch.float64)
        weight = torch.exp(law.log_det(u))
        total += float(weight.sum())
        squares += float(weight.square().sum())
    mean = total / n
    variance = max(squares / n - mean * mean, 0.0)
    return (
        log_ball_volume(d, radius**2) + math.log(mean), math.sqrt(variance / n) / mean
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--research",
        type=Path,
        required=True,
        help="path of the research/ folder of the Overleaf repository"
    )
    results = parser.parse_args().research / "results"

    controls = {
        (r["case"], int(r["d"])): math.log(float(r["volume_opt"]))
        for r in read(results / "optimum" / "controls.csv")
    }
    stress = read(results / "stress.csv")
    nominal = read(results / "optimum" / "nominal.csv")

    values = []
    for d in DIMENSIONS:
        log_ball, error = bend_ball(d)
        values.append(
            {
                "law": "bend",
                "d": d,
                "mass": MASS,
                "log_volume_ball": repr(log_ball),
                "log_volume_opt": repr(controls[("bend", d)]),
                "ball_source":
                f"uniform sampling of the ball here, relative se {error:.1e}",
                "opt_source": "research/results/optimum/controls.csv",
            }
        )
    for row in stress:
        if row["case"] == "periodic" and row["method"] == "ball":
            values.append(
                {
                    "law": "periodic",
                    "d": int(row["d"]),
                    "mass": MASS,
                    "log_volume_ball": repr(math.log(float(row["volume_ball"]))),
                    "log_volume_opt": repr(math.log(float(row["volume_opt"]))),
                    "ball_source": "research/results/stress.csv",
                    "opt_source": "research/results/stress.csv",
                }
            )

    methods = []
    for rows, source in (
        (nominal, "research/results/optimum/nominal.csv"),
        (stress, "research/results/stress.csv")
    ):
        for row in rows:
            methods.append(
                {
                    "law": row["case"],
                    "d": int(row["d"]),
                    "method": method_name(row["method"]),
                    "ratio_to_opt": f"{float(row['ratio_opt']):.6g}",
                    "recovered_pct": f"{float(row['recovered_pct']):.4g}",
                    "seeds": 1,
                    "source": source,
                }
            )

    # Lognormal, dimension two: mean of the three repeat files at mass 0.95.
    ratios = defaultdict(list)
    for seed in (2028, 2029, 2030):
        for row in read(results / f"repeat-{seed}.csv"):
            if row["case"] == "lognormal" and abs(float(row["mass"]) - MASS) < 1e-9:
                ratios[method_name(row["method"]
                                   )].append(float(row["ratio_to_identity"]))
    exact = exact_reference("lognormal", 2, MASS)
    for name, entries in ratios.items():
        to_ball = sum(entries) / len(entries)
        methods.append(
            {
                "law": "lognormal",
                "d": 2,
                "method": name,
                "ratio_to_opt": f"{to_ball * exact.ball_over_opt:.6g}",
                "recovered_pct":
                f"{100.0 * (1.0 - to_ball) / exact.available_gain:.4g}",
                "seeds": len(entries),
                "source":
                "research/results/repeat-2028..2030.csv, exact references here",
            }
        )

    for path, rows in ((VALUES_FILE, values), (METHODS_FILE, methods)):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
