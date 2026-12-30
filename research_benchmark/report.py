"""Print the rearrangement results next to the methods of the ``research/`` benchmark.

    PYTHONPATH=src python research_benchmark/report.py
    PYTHONPATH=src python research_benchmark/report.py --write

Entries are the share of the attainable volume gain recovered at the given mass, in
percent: 100 reaches the minimum volume, 0 is the transported ball, and a
negative value is worse than the ball. Rows of this repository are means over
seeds; the spread is the standard deviation across seeds, or the Monte Carlo
standard error of the evaluation when there is a single seed.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from references import other_methods

HERE = Path(__file__).resolve().parent
OTHER_COLUMNS = (
    ("flow_fixed", "their flow, fixed"), ("flow_variable", "their flow, variable"),
    ("shell_80", "80 shells"), ("shell_320", "320 shells")
)


def load(path: Path, mass: float) -> dict[tuple[str, int, str], list[dict[str, str]]]:
    groups = defaultdict(list)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if abs(float(row["mass"]) - mass) < 1e-9:
                groups[(row["law"], int(row["d"]), row["tag"])].append(row)
    return groups


def summarise(rows: list[dict[str, str]]) -> dict[str, float | int]:
    recovered = [float(r["recovered_pct"]) for r in rows]
    spread = (
        statistics.stdev(recovered)
        if len(rows) > 1 else float(rows[0]["recovered_se_pct"])
    )
    return {
        "seeds":
        len(rows),
        "recovered":
        statistics.fmean(recovered),
        "spread":
        spread,
        "ratio_to_opt":
        statistics.fmean(float(r["ratio_to_opt"]) for r in rows),
        "ball_over_opt":
        float(rows[0]["ball_over_opt"]),
        "mass":
        100.0 * statistics.fmean(float(r["achieved_mass"]) for r in rows),
        "inverse_gap":
        statistics.fmean(
            float(r["ratio_inverse"]) - float(r["ratio_forward"]) for r in rows
        ),
    }


def table(groups, with_other_methods: bool = True) -> list[str]:
    header = [
        "law", "d", "setting", "seeds", "ball / min", "ours / min", "ours, recovered %",
        "mass %"
    ] + [label for _, label in OTHER_COLUMNS]
    lines = [
        "| " + " | ".join(header) + " |", "|" +
        "|".join(["---", "---:", "---", "---:"] + ["---:"] * (len(header) - 4)) + "|"
    ]
    for (law, d, tag) in sorted(groups, key=lambda key: (key[1], key[0], key[2])):
        summary = summarise(groups[(law, d, tag)])
        theirs = (
            {
                row["method"]: row["recovered_pct"]
                for row in other_methods(law, d)
            } if with_other_methods else {}
        )
        # Nothing can be recovered when the ball is already optimal.
        recovered = (
            "n/a" if math.isnan(summary["recovered"]) else
            f"{summary['recovered']:.1f} ± {summary['spread']:.1f}"
        )
        cells = [
            law,
            str(d), tag,
            str(summary["seeds"]), f"{summary['ball_over_opt']:.3f}",
            f"{summary['ratio_to_opt']:.3f}", recovered, f"{summary['mass']:.2f}"
        ]
        cells += [
            f"{float(theirs[name]):.1f}" if name in theirs else "n/a"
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
    parser.add_argument(
        "--mass",
        type=float,
        default=0.95,
        help="coverage level to report; the other methods are "
        "tabulated at 0.95 only"
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="also write results/summary.md next to the CSV file"
    )
    args = parser.parse_args()
    lines = table(
        load(args.results, args.mass), with_other_methods=abs(args.mass - 0.95) < 1e-9
    )
    print("\n".join(lines))
    if args.write:
        target = args.results.with_name("summary.md")
        target.write_text("\n".join(lines) + "\n")
        print(f"\nWrote {target}")


if __name__ == "__main__":
    main()
