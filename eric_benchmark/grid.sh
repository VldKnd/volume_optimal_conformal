#!/usr/bin/env bash
# Comparison asked by Eric on his five fixed transports: with one field and one
# budget, training at 95% only against training on several levels, and the mean
# of the log costs against the logarithm of the estimated volume.
#
#   nohup bash eric_benchmark/grid.sh > grid.log 2>&1 &    # start, safe to log out
#   tail -f grid.log                                        # follow
#   bash eric_benchmark/grid.sh status                      # table of what is finished
#
# Every fit uses the sparse band field (one potential per pair of adjacent
# coordinates), EPOCHS x STEPS_PER_EPOCH optimiser steps of POINTS points
# (default 10 x 100 x 480 = 480,000 trajectories), and is evaluated at 95%, at
# the nominal cutoff and after calibration with 4,000 and 64,000 points.
#
#   scheme    levels of a step                         groups x points
#   only95    0.95                                     1 x POINTS
#   levels3   0.5, 0.8, 0.95 (those of NeuralFlow.fit) 3 x POINTS/3
#   all       6 draws, uniform on (0, 1)               6 x POINTS/6
#   band      6 draws, uniform on TARGET +- BAND       6 x POINTS/6
#             (default 0.95 +- 0.02; not in the default SCHEMES)
#
#   criterion mean       mean of log |det D(T o S)|, the loss of this repository
#             logvolume  log of the estimated volume, one estimate per group
#
# Settings are environment variables, for example
#   DIMS="32 64" LAWS="clusters dense rings tail shear" bash eric_benchmark/grid.sh
# A second call with the same NAME skips the fits that are finished.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

DIMS=${DIMS:-"8 16"}
LAWS=${LAWS:-"clusters dense"}
SEEDS=${SEEDS:-"0 1 2 3"}
SCHEMES=${SCHEMES:-"only95 levels3 all"}
CRITERIA=${CRITERIA:-"mean logvolume"}
TARGET=${TARGET:-0.95}                # centre of the band scheme
BAND=${BAND:-0.02}                    # its half-width
POINTS=${POINTS:-480}
STEPS_PER_EPOCH=${STEPS_PER_EPOCH:-100}
EPOCHS=${EPOCHS:-10}
NAME=${NAME:-comparison}
EXTRA=${EXTRA:-}                      # further options of run.py, for every fit
OUT=eric_benchmark/results/$NAME

if [ -z "${PYTHON:-}" ]; then
    if [ -x .venv/bin/python ]; then
        PYTHON=.venv/bin/python
    else
        PYTHON=$(command -v python3 || command -v python)
    fi
fi

export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BAND_LOW=$(awk -v t="$TARGET" -v b="$BAND" 'BEGIN {printf "%g", t - b}')
BAND_HIGH=$(awk -v t="$TARGET" -v b="$BAND" 'BEGIN {printf "%g", t + b}')
export PYTHON OUT POINTS STEPS_PER_EPOCH EPOCHS EXTRA BAND_LOW BAND_HIGH

stamp() { date "+%Y-%m-%d %H:%M:%S"; }

table() {
    local files=("$OUT"/runs/*.csv)
    if [ ! -e "${files[0]}" ]; then
        echo "No finished fit in $OUT/runs yet."
        return 0
    fi
    head -n 1 "${files[0]}" > "$OUT/rearrangement.csv"
    for file in "${files[@]}"; do
        tail -n +2 "$file" >> "$OUT/rearrangement.csv"
    done
    "$PYTHON" eric_benchmark/report.py --results "$OUT/rearrangement.csv" --write
}

run_fit() {
    local seed=$1 d=$2 scheme=$3 criterion=$4 law=$5 groups levels
    local name=${law}_d${d}_${scheme}_${criterion}_seed${seed}
    local csv=$OUT/runs/$name.csv log=$OUT/logs/$name.log
    if [ -s "$csv" ]; then
        echo "$(stamp)  kept     $name"
        return 0
    fi
    case $scheme in
        only95) groups=1; levels="--levels 0.95" ;;
        levels3) groups=3; levels="--levels 0.5 0.8 0.95" ;;
        all) groups=6; levels="--mass-range 0 1" ;;
        band) groups=6; levels="--mass-range $BAND_LOW $BAND_HIGH" ;;
        *) echo "Unknown scheme $scheme"; return 0 ;;
    esac
    # shellcheck disable=SC2086
    set -- eric_benchmark/run.py --laws "$law" --dims "$d" --seeds "$seed" \
        --criterion "$criterion" $levels --epochs "$EPOCHS" \
        --conditions $((groups * STEPS_PER_EPOCH)) --batch-size "$groups" \
        --mc-samples $((POINTS / groups)) --tag "${scheme}_${criterion}" \
        --save-flows "$OUT/flows" --threads 1 $EXTRA
    echo "PYTHONPATH=src python $* --out $csv" >> "$OUT/commands.txt"
    echo "$(stamp)  start    $name"
    rm -f "$csv.partial"
    if "$PYTHON" "$@" --out "$csv.partial" > "$log" 2>&1; then
        mv "$csv.partial" "$csv"
        echo "$(stamp)  done     $name"
    else
        echo "$name" >> "$OUT/failed.txt"
        echo "$(stamp)  FAILED   $name, see $log"
    fi
}
export -f run_fit stamp

if [ "${1:-}" = status ]; then
    total=$(find "$OUT/runs" -name "*.csv" 2> /dev/null | wc -l)
    echo "$total fits finished in $OUT."
    table
    exit 0
fi

if [ $((POINTS % 6)) -ne 0 ]; then
    echo "POINTS must be a multiple of 6, so that 1, 3 and 6 groups divide it."
    exit 1
fi
if ! "$PYTHON" -c "import torch, scipy, pydantic, tqdm" 2> /dev/null; then
    echo "$PYTHON cannot import torch, scipy, pydantic and tqdm."
    echo "Run 'uv sync' in $(pwd), or set PYTHON to the interpreter of the project."
    exit 1
fi

mkdir -p "$OUT/runs" "$OUT/logs" "$OUT/flows"
rm -f "$OUT/failed.txt"

# One fit needs about 1.3 GB in dimension 8 and 1.8 GB in dimension 16.
largest=0
for d in $DIMS; do
    [ "$d" -gt "$largest" ] && largest=$d
done
# nproc follows OMP_NUM_THREADS, which is set to one above.
cores=$(env -u OMP_NUM_THREADS nproc 2> /dev/null || getconf _NPROCESSORS_ONLN)
if [ -z "${JOBS:-}" ]; then
    JOBS=$cores
    if [ -r /proc/meminfo ]; then
        free_mb=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
        by_memory=$((free_mb / (1200 + 80 * largest)))
        [ "$by_memory" -lt "$JOBS" ] && JOBS=$by_memory
    fi
    [ "$JOBS" -lt 1 ] && JOBS=1
fi

{
    echo "date          $(stamp)"
    echo "host          $(hostname), $cores cores, $JOBS fits at a time"
    echo "commit        $(git rev-parse HEAD 2> /dev/null || echo unknown)"
    echo "branch        $(git rev-parse --abbrev-ref HEAD 2> /dev/null || echo unknown)"
    echo "remote        $(git config --get remote.origin.url 2> /dev/null || echo unknown)"
    echo "uncommitted   $(git status --porcelain -- src eric_benchmark ':!eric_benchmark/results' 2> /dev/null | wc -l) files under src and eric_benchmark"
    "$PYTHON" -c "
import platform, numpy, scipy, torch
print('python       ', platform.python_version(), platform.system(), platform.machine())
print('packages      torch', torch.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
    echo "laws          $LAWS"
    echo "dimensions    $DIMS"
    echo "seeds         $SEEDS"
    echo "schemes       $SCHEMES"
    echo "band          $BAND_LOW to $BAND_HIGH"
    echo "criteria      $CRITERIA"
    echo "budget        $EPOCHS epochs x $STEPS_PER_EPOCH steps x $POINTS points"
    echo "extra         ${EXTRA:-none}"
    echo
} | tee -a "$OUT/environment.txt"

if [ -z "${SKIP_TESTS:-}" ]; then
    echo "$(stamp)  unit tests (SKIP_TESTS=1 to skip)"
    if ! "$PYTHON" -m unittest discover -s eric_benchmark > "$OUT/logs/tests.log" 2>&1; then
        tail -n 30 "$OUT/logs/tests.log"
        echo "The unit tests fail on this machine. Nothing was run."
        exit 1
    fi
    tail -n 3 "$OUT/logs/tests.log"
fi

fits=0
list=$(mktemp)
for seed in $SEEDS; do
    for d in $DIMS; do
        for scheme in $SCHEMES; do
            for criterion in $CRITERIA; do
                for law in $LAWS; do
                    echo "$seed $d $scheme $criterion $law" >> "$list"
                    fits=$((fits + 1))
                done
            done
        done
    done
done
echo "$(stamp)  $fits fits, $JOBS at a time, results in $OUT"
xargs -P "$JOBS" -L 1 bash -c 'run_fit "$@"' _ < "$list"
rm -f "$list"

echo
echo "$(stamp)  finished"
table
if [ -s "$OUT/failed.txt" ]; then
    echo
    echo "$(wc -l < "$OUT/failed.txt") fits failed, listed in $OUT/failed.txt. Call the script again to retry them."
    exit 1
fi
