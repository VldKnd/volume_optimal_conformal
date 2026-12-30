"""Run the methods of the Overleaf code on the transports fitted on this machine.

    PYTHONPATH=src python eric_benchmark/real_baselines.py --workers 3

``real.py`` records whether each transport that it fits has the fingerprint of
the archived results. When it has not (another platform or other package
versions), the archived volumes of the ball, the two flows, the shell maps,
PCP and CP2-PCP belong to slightly different transports. This script calls
``fit_once`` of ``real_repeated.py`` and ``rerun`` of ``real_integration.py``
unchanged, so that all methods are measured on the transports of this
machine. Their output goes to ``results/real/baselines``, in the layout of
the archive (``fits/``, ``integration/``, ``strata/``). Nothing is written in
the checkout. A fit that exists is not computed again.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from real import DEFAULT_CHECKOUT, FIT_SEEDS, HERE, TASKS, original


def work(job) -> None:
    task, seeds, download, checkout, out, refine = job
    rr = original(checkout)
    rr.OUT = Path(out)
    # Imported after the line above: it copies OUT when it is loaded.
    import real_integration
    torch.set_num_threads(1)
    refine = refine and task in real_integration.TASKS
    fits = [s for s in seeds if not (rr.OUT / "fits" / f"{task}_{s}.csv").exists()]
    more = [
        s for s in seeds
        if refine and not (rr.OUT / "integration" / f"{task}_{s}.csv").exists()
    ]
    if not fits and not more:
        print(task, "kept", flush=True)
        return
    data = rr.prepare(task, download)
    for seed in fits:
        rr.fit_once(task, seed, data)
    train, observations, _, _, _, scales = data
    for seed in more:
        real_integration.rerun(task, train, observations, seed, scales)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--fit-seeds", nargs="+", type=int, default=FIT_SEEDS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--no-integration",
        action="store_true",
        help="skip the refined volumes of real_integration.py"
    )
    parser.add_argument("--checkout", type=Path, default=DEFAULT_CHECKOUT)
    parser.add_argument(
        "--out", type=Path, default=HERE / "results" / "real" / "baselines"
    )
    args = parser.parse_args()
    jobs = [
        (
            task, tuple(args.fit_seeds), args.download, args.checkout,
            args.out.resolve(), not args.no_integration
        ) for task in dict.fromkeys(args.tasks)
    ]
    if args.workers == 1:
        for job in jobs:
            work(job)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(work, jobs))


if __name__ == "__main__":
    main()
