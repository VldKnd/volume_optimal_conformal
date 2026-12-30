"""Print the benchmark rows next to the methods of ``research/``.

    python rearrangement_benchmark/report.py
    python rearrangement_benchmark/report.py --markdown

Volumes are divided by the exact minimum: 1 is optimal, and the ball column
is the starting point. ``check`` is the Monte Carlo volume of the ball over its
exact value. Away from 1 it says that the uniform draws miss the zones that
carry the volume, and the forward estimate is then marked with ``?``. The
last columns copy the flows and the shell maps of the ``research/`` benchmark
where it published the same case.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OTHERS = ("flow_fixed", "flow_variable", "shell_80", "shell_320")


def published() -> dict[tuple[str, int], dict[str, float]]:
    table: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    path = HERE / "published_methods.csv"
    if path.exists():
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["potential"], int(row["d"]))
                table[key][row["method"]] = float(row["volume_over_opt"])
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=HERE / "results" / "rearrangement.csv"
    )
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    with args.results.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    others = published()
    header = [
        "potential", "d", "levels", "ball", "this flow", "se", "inverse", "check",
        "gain %", "mass %", "misplaced %", "seeds"
    ] + list(OTHERS)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["group"], row["potential"], int(row["d"]), row["tag"])].append(row)
    lines = []
    for (group, potential, d, tag), members in sorted(groups.items()):

        def mean(key: str) -> float:
            return sum(float(row[key]) for row in members) / len(members)

        doubt = "?" if abs(mean("ball_check") - 1.0) > 0.1 else ""
        line = [
            f"{group} {potential}",
            str(d),
            tag,
            f"{mean('ball_over_opt'):.4g}",
            f"{mean('volume_over_opt'):.4g}{doubt}",
            f"{mean('volume_over_opt_se'):.2g}",
            f"{mean('volume_over_opt_inverse'):.4g}",
            f"{mean('ball_check'):.2f}",
            f"{mean('gain_pct'):.1f}",
            f"{100 * mean('achieved_mass'):.2f}",
            f"{100 * mean('misplaced_mass'):.2f}",
            str(len(members)),
        ]
        for method in OTHERS:
            value = others.get((potential, d), {}).get(method)
            line.append("--" if value is None else f"{value:.4g}")
        lines.append(line)
    if args.markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for line in lines:
            print("| " + " | ".join(line) + " |")
        return
    widths = [
        max(len(header[i]), *(len(line[i]) for line in lines))
        for i in range(len(header))
    ]
    for line in [header] + lines:
        print("  ".join(cell.ljust(width) for cell, width in zip(line, widths)))


if __name__ == "__main__":
    main()
