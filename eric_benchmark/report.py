"""Print the rearrangement results next to the methods of the Overleaf code.

    PYTHONPATH=src python eric_benchmark/report.py
    PYTHONPATH=src python eric_benchmark/report.py --write

One line per law, dimension, setting and cutoff. ``without conformal`` is the
region of Gaussian mass 95%; the other cutoffs average over the conformal threshold from
that many calibration points. Volumes are divided by the minimum volume for
the same cutoff, so 1 is optimal. ``recovered`` is the share of the gap between
the ball and the minimum that is closed, in percent: 0 is the ball and a
negative value is worse than the ball. Rows of this repository are means over
seeds; the error is the standard deviation across seeds, or the Monte Carlo
standard error of the evaluation when there is a single seed. The columns of
the Overleaf code (its two flows and its shell maps, four seeds each) exist
for the calibrated cutoffs only.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from references import published_methods

HERE = Path(__file__).resolve().parent
OTHER_COLUMNS = (
    ("shared", "flow, fixed"), ("nested", "flow, variable"),
    ("80", "80 shells"), ("320", "320 shells")
)


def load(path: Path, mass: float):
    groups = defaultdict(list)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if abs(float(row["mass"]) - mass) < 1e-9:
                key = (row["law"], int(row["d"]), row["tag"], int(row["n_cal"]))
                groups[key].append(row)
    return groups


def mean(rows, field: str) -> float:
    return statistics.fmean(float(row[field]) for row in rows)


def spread(rows, field: str, error_field: str) -> float:
    if len(rows) > 1:
        return statistics.stdev(float(row[field]) for row in rows)
    return float(rows[0][error_field])


def table(groups, mass: float) -> list[str]:
    header = [
        "law", "d", "setting", "cutoff", "seeds", "coverage %", "ball / min",
        "Vladimir's implementation / min", "ball / Vladimir's implementation",
        "recovered %", "inverse check"
    ] + [label for _, label in OTHER_COLUMNS]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---", "---:", "---", "---"] + ["---:"] *
                       (len(header) - 4)) + "|"
    ]
    for key in sorted(groups, key=lambda k: (k[1], k[0], k[2], k[3])):
        law, d, tag, n_cal = key
        rows = groups[key]
        recovered = mean(rows, "recovered_pct")
        cells = [
            law,
            str(d),
            tag,
            "without conformal" if n_cal == 0 else f"n = {n_cal:,}",
            str(len(rows)),
            f"{100 * mean(rows, 'coverage'):.2f} "
            f"({100 * mean(rows, 'target_coverage'):.2f})",
            f"{mean(rows, 'ball_over_min'):.3f}",
            f"{mean(rows, 'ours_over_min'):.3f} ± "
            f"{spread(rows, 'ours_over_min', 'ours_over_min_se'):.3f}",
            f"{mean(rows, 'ball_over_ours'):.3f}",
            # Nothing can be recovered when the ball is already optimal.
            "n/a" if math.isnan(recovered) else f"{recovered:.1f} ± "
            f"{spread(rows, 'recovered_pct', 'recovered_se_pct'):.1f}",
            # Ratio to the ball by the inverse estimator over the reported one.
            f"{mean(rows, 'ratio_inverse') / mean(rows, 'ratio_forward'):.3f}",
        ]
        try:
            theirs = published_methods(law, d, mass, n_cal) if n_cal else {}
        except KeyError:
            theirs = {}
        cells += [
            f"{theirs[name]:.3f}" if name in theirs else "n/a"
            for name, _ in OTHER_COLUMNS
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--results", type=Path, default=HERE / "results" / "rearrangement.csv"
    )
    parser.add_argument("--mass", type=float, default=0.95)
    parser.add_argument(
        "--write",
        action="store_true",
        help="also write summary.md next to the CSV file"
    )
    args = parser.parse_args()
    lines = table(load(args.results, args.mass), args.mass)
    print("\n".join(lines))
    if args.write:
        target = args.results.with_name("summary.md")
        target.write_text("\n".join(lines) + "\n")
        print(f"\nWrote {target}")


if __name__ == "__main__":
    main()
