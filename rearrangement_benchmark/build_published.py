"""Copy the values of the ``research/`` benchmark that this folder is checked against.

    PYTHONPATH=src python rearrangement_benchmark/build_published.py \
        --research ~/2026_volume_optimal_conformal/research

``research`` is the folder of that name in the Overleaf project. Two files are
written next to this script:

``research_values.json``   the log cost of every potential at a few fixed
                           points, evaluated by the code of ``research/python``,
                           and its reference volumes: ``results/gains/references.csv``,
                           ``results/gains/funnel_ref.csv``, the radial closed
                           form and the mixture lower bounds of ``gaps.py``;
``published_methods.csv``  the volumes reached by its flows and shell maps at
                           mass .95, from ``results/gains/comparison.csv`` and,
                           for the controls, from
                           ``research_benchmark/reference_methods.csv``.

Only the tests and ``report.py`` read these files. Nothing in ``research/`` is
needed to run the benchmark itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOG_2PI = math.log(2.0 * math.pi)
POINTS = 6
# (potential, dimension) pairs at which the log cost is recorded.
CASES = (
    ("exponentials:sigma=0.25", 3),
    ("exponentials:sigma=0.5", 3),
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
RADIAL = ((2, 2.0), (8, 3.0), (16, 3.0), (32, 2.5), (64, 2.0), (64, 2.25), (64, 2.5))
GRID = (
    (2, 2, 8), (2, 2, 32), (8, 4, 16), (8, 4, 32), (32, 4, 16), (64, 4, 8), (64, 4, 16),
    (64, 4, 32)
)
METHODS = {
    "shared": "flow_fixed",
    "nested": "flow_variable",
    "80": "shell_80",
    "320": "shell_320"
}


def log_cost(spec: str, z: np.ndarray, modules) -> np.ndarray:
    """Evaluate ``-log p(T z)`` with the code of ``research/python``."""
    generate, gaps, seven, targets, stress = modules
    name, _, tail = spec.partition(":")
    values = dict(item.split("=") for item in filter(None, tail.split(",")))
    d = z.shape[1]
    if name == "exponentials":
        return generate.log_cost(z, "skew", float(values["sigma"]))
    if name == "funnel":
        return generate.log_cost(z, "funnel", float(values["b"]))
    if name == "centre":
        return gaps.Radial(d, float(values["a"])).log_cost(z)
    if name == "grid":
        return gaps.Mixture(d, int(values["p"]), float(values["L"])).log_cost(z)
    if name == "seven":
        return seven.energy(z)
    if name in ("linear", "periodic"):
        scale = stress.log_scale(z[:, ::2], name).sum(1)
        return 0.5 * (d * LOG_2PI + (z * z).sum(1)) + scale
    return targets.Target({"curved": "bend"}.get(name, name), d).log_cost(z)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", type=Path, required=True)
    parser.add_argument(
        "--controls",
        type=Path,
        default=HERE.parent / "research_benchmark" / "reference_methods.csv",
    )
    args = parser.parse_args()
    research = args.research.expanduser().resolve()
    gains = research / "results" / "gains"
    # storage.py of research/ creates its output folder on import.
    os.environ.setdefault("GAIN_RESULTS", str(gains))
    sys.path[:0] = [str(research / "python" / "gains"), str(research / "python")]
    import gaps
    import generate
    import seven
    import stress
    import targets

    modules = (generate, gaps, seven, targets, stress)
    rng = np.random.default_rng(20261229)
    points = []
    for spec, d in CASES:
        z = np.round(1.3 * rng.normal(size=(POINTS, d)), 6)
        points.append(
            {
                "potential": spec,
                "d": d,
                "z": z.tolist(),
                "log_cost": log_cost(spec, z, modules).tolist(),
            }
        )

    references = []
    for file, name, key in (
        ("references.csv", "exponentials", "sigma"), ("funnel_ref.csv", "funnel", "b")
    ):
        with (gains / file).open(newline="") as handle:
            for row in csv.DictReader(handle):
                if name == "funnel" and float(row["sigma"]) == 0:
                    continue
                d = int(row["d"])
                references.append(
                    {
                        "potential": f"{name}:{key}={float(row['sigma']):g}",
                        "d": d,
                        "mass": float(row["level"]),
                        "log_volume_ball": float(row["log_ball"]),
                        "log_volume_opt": float(row["log_opt"]),
                        # research/ counts the cutoff in -log density.
                        "cutoff": float(row["cutoff"]) - 0.5 * d * LOG_2PI,
                        "source": f"research/results/gains/{file}",
                    }
                )
    ratios = []
    for d, a in RADIAL:
        law = gaps.Radial(d, a)
        ratios.append(
            {
                "potential": f"centre:a={a:g}",
                "d": d,
                "mass": 0.95,
                "ball_over_opt": float(law.volume(0.0, 0.95) / law.optimum(0.95)),
                "source": "research/python/gaps.py, Radial",
            }
        )
    bounds = []
    for d, p, length in GRID:
        bounds.append(
            {
                "potential": f"grid:p={p},L={length:g}",
                "d": d,
                "mass": 0.95,
                "ball_over_opt_lower":
                float(gaps.Mixture(d, p, length).ball_lower(0.95)),
                "source": "research/python/gaps.py, Mixture.ball_lower",
            }
        )
    with (HERE / "research_values.json").open("w") as handle:
        json.dump(
            {
                "log_cost": points,
                "references": references,
                "ratios": ratios,
                "lower_bounds": bounds
            },
            handle,
            indent=1,
        )

    methods = []
    with (gains / "comparison.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            name, key = ("exponentials",
                         "sigma") if row["case"] == "skew" else ("funnel", "b")
            ball, volume = float(row["ball_over_opt"]), float(row["nominal_over_opt"])
            methods.append(
                {
                    "potential": f"{name}:{key}={float(row['par']):g}",
                    "d": int(row["d"]),
                    "method": METHODS[row["method"]],
                    "volume_over_opt": volume,
                    "gain_pct": 100.0 * (ball - volume) / (ball - 1.0),
                    "seeds": int(row["repeats"]),
                    "source": "research/results/gains/comparison.csv",
                }
            )
    if args.controls.exists():
        names = {"bend": "curved", "mixture": "mixture:s=2.5"}
        with args.controls.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["method"] == "ball":
                    continue
                methods.append(
                    {
                        "potential": names.get(row["law"], row["law"]),
                        "d": int(row["d"]),
                        "method": row["method"],
                        "volume_over_opt": float(row["ratio_to_opt"]),
                        "gain_pct": float(row["recovered_pct"]),
                        "seeds": int(row["seeds"]),
                        "source": row["source"],
                    }
                )
    with (HERE / "published_methods.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(methods[0]))
        writer.writeheader()
        writer.writerows(methods)
    print(
        f"{len(points)} point sets, {len(references)} reference rows, "
        f"{len(ratios)} radial ratios, {len(bounds)} lower bounds, "
        f"{len(methods)} method rows"
    )


if __name__ == "__main__":
    main()
