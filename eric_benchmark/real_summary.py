"""Table of the real-data runs next to the methods of the Overleaf code.

    PYTHONPATH=src python eric_benchmark/real_summary.py --write

For a task, a calibration size and a method, the saving is
``100 (1 - mean volume / mean volume of the ball)``, with both means over the
fitted transports, as in ``Experiments.tex``. The range is over the individual
fits. Coverage is the mean observed test coverage. The last columns are the
savings of the two flows and the two shell maps of the Overleaf code: from its
archive, or from ``results/real/baselines`` when ``real_baselines.py`` was run
(``--baselines``), which is the paired comparison when the transports of this
machine are not the archived ones.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from real import DEFAULT_CHECKOUT, HERE, TASKS

OTHER = (
    ("fixed", "flow, fixed"), ("variable", "flow, variable"), ("K80", "80 shells"),
    ("K320", "320 shells")
)


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def runs(folder: Path) -> list[dict]:
    """All rows of the runs, with the ball of a transport kept once."""
    rows, seen = [], set()
    for path in sorted(folder.glob("*.csv")):
        for row in read(path):
            key = (row["task"], row["fit_seed"], row["n_cal"], row["method"],
                   row["flow_seed"])
            if row["method"] == "ball" and key in seen:
                continue
            seen.add(key)
            rows.append(row)
    return rows


def archive_volumes(checkout: Path) -> dict:
    """Mean volume per task, calibration size and method in the archive."""
    path = checkout / "research" / "results" / "transfer" / "repeated" / "analysis.csv"
    volumes = defaultdict(list)
    if path.is_file():
        for row in read(path):
            key = (row["task"], int(row["n_cal"]), row["method"])
            volumes[key].append(float(row["volume"]))
    return volumes


def baseline_volumes(folder: Path) -> dict:
    """The same from a run of ``real_baselines.py``: refined volumes first."""
    volumes = defaultdict(list)
    for path in sorted((folder / "fits").glob("*.csv")):
        values = {(r["task"], int(r["n_cal"]), r["method"]): float(r["volume"])
                  for r in read(path)}
        refined = folder / "integration" / path.name
        if refined.is_file():
            values.update({
                (r["task"], int(r["n_cal"]), r["method"]): float(r["volume"])
                for r in read(refined)
            })
        for key, value in values.items():
            volumes[key].append(value)
    return volumes


def saving(volumes: dict, task: str, n: int, method: str) -> str:
    ours, ball = volumes.get((task, n, method)), volumes.get((task, n, "ball"))
    if not ours or not ball:
        return "n/a"
    return f"{100 * (1 - statistics.fmean(ours) / statistics.fmean(ball)):.2f}"


def table(rows: list[dict], others: dict, sizes: list[int]) -> list[str]:
    header = [
        "task", "d", "calibration", "method", "fits", "transports as archived",
        "saving %", "range over fits", "coverage %", "ball coverage %"
    ] + [label for _, label in OTHER]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---", "---:", "---:", "---"] + ["---:"] *
                       (len(header) - 4)) + "|"
    ]
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], int(row["n_cal"]), row["method"]].append(row)
    methods = sorted({key[2] for key in groups} - {"ball"})
    for task in TASKS:
        for n in sizes:
            ball = {r["fit_seed"]: r for r in groups.get((task, n, "ball"), [])}
            for method in methods:
                fits = groups.get((task, n, method), [])
                if not fits:
                    continue
                # A ratio of means over the same transports, flow seeds pooled.
                volume = statistics.fmean(float(r["volume"]) for r in fits)
                reference = statistics.fmean(
                    float(ball[r["fit_seed"]]["volume"]) for r in fits
                )
                each = [float(r["saving_pct"]) for r in fits]
                ball_coverage = [float(ball[r["fit_seed"]]["coverage"]) for r in fits]
                cells = [
                    task, fits[0]["d"], f"{n:,}", method,
                    str(len(fits)),
                    f"{sum(int(r['transport_in_archive']) for r in fits)}",
                    f"{100 * (1 - volume / reference):.2f}",
                    f"{min(each):.2f} to {max(each):.2f}",
                    f"{100 * statistics.fmean(float(r['coverage']) for r in fits):.2f}",
                    f"{100 * statistics.fmean(ball_coverage):.2f}",
                ] + [saving(others, task, n, name) for name, _ in OTHER]
                lines.append("| " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=HERE / "results" / "real")
    parser.add_argument(
        "--baselines",
        type=Path,
        default=None,
        help="output of real_baselines.py; default: results/real/baselines when "
        "it exists, the archive of the checkout otherwise"
    )
    parser.add_argument("--checkout", type=Path, default=DEFAULT_CHECKOUT)
    parser.add_argument("--sizes", nargs="+", type=int, default=[8000])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = runs(args.results / "runs")
    if not rows:
        print(f"No finished fit in {args.results / 'runs'} yet.")
        return
    baselines = args.baselines or args.results / "baselines"
    if (baselines / "fits").is_dir():
        others, source = baseline_volumes(baselines), str(baselines)
    else:
        others, source = archive_volumes(args.checkout), "the archive of the checkout"
    lines = table(rows, others, args.sizes)
    lines += ["", f"Columns of the Overleaf code from {source}."]
    print("\n".join(lines))
    if args.write:
        with (args.results / "runs.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (args.results / "summary.md").write_text("\n".join(lines) + "\n")
        print(f"\nWrote {args.results / 'summary.md'}")


if __name__ == "__main__":
    main()
