#!/usr/bin/env bash
# Everything that is left after the first comparison of grid.sh (89 of its 96
# fits were finished), on the synthetic laws and on the real data.
#
#   nohup bash eric_benchmark/remaining.sh > remaining.log 2>&1 &   # start
#   tail -f remaining.log                                           # follow
#   bash eric_benchmark/remaining.sh status                         # tables so far
#   bash eric_benchmark/remaining.sh plan                           # what would run
#
# Stages, run in this order (STAGES selects them):
#
#   finish     the fits of the first comparison that are missing
#   band       clusters and dense with levels uniform on 0.95 +- 0.02
#   laws       rings, tail and shear, with the three schemes all, band, only95
#   real       the seven real-data settings of the Overleaf code, three fitted
#              transports each, with the three schemes all, band, only
#   baselines  not run by default: the methods of the Overleaf code on the
#              transports fitted on this machine (see real_baselines.py)
#   high       not run by default: the five laws in dimensions 32 and 64
#
# The three schemes train one flow on all coverage levels, on a band of +- 2%
# around 95%, or at 95% only, with the criterion of this repository (the mean
# of the log costs) and the budget of grid.sh: 1,000 steps of 480 points.
#
# Every stage skips the fits that are finished, so the script can be stopped
# and started again. Settings are environment variables, for example
#   STAGES="real" TASKS="roads power" bash eric_benchmark/remaining.sh
#   STAGES="laws" JOBS=8 bash eric_benchmark/remaining.sh
#
# The real stage needs a checkout of the Overleaf repository (RESEARCH_CHECKOUT,
# by default ../2026_volume_optimal_conformal) and its packages, pandas among
# them. It downloads the five UCI archives into output/uci of that checkout
# (about 1 GB; DOWNLOAD=0 to forbid it). The loaders of the Overleaf code
# refuse an archive whose SHA-256 is not the expected one.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

STAGES=${STAGES:-"finish band laws real"}
DIMS=${DIMS:-"8 16"}
HIGH_DIMS=${HIGH_DIMS:-"32 64"}
SEEDS=${SEEDS:-"0 1 2 3"}
CRITERIA=${CRITERIA:-"mean"}
FIRST_LAWS=${FIRST_LAWS:-"clusters dense"}        # laws of the first comparison
OTHER_LAWS=${OTHER_LAWS:-"rings tail shear"}
SCHEMES=${SCHEMES:-"only95 band all"}             # of the stages laws and high
TARGET=${TARGET:-0.95}
BAND=${BAND:-0.02}
POINTS=${POINTS:-480}
STEPS_PER_EPOCH=${STEPS_PER_EPOCH:-100}
EPOCHS=${EPOCHS:-10}
NAME=${NAME:-comparison}                          # folder of the synthetic fits

TASKS=${TASKS:-"power roads beijing power8 year gas power8scale"}
FIT_SEEDS=${FIT_SEEDS:-"7511 13627 24943"}        # transport fits of the Overleaf code
REAL_SCHEMES=${REAL_SCHEMES:-"all band only"}
FLOW_SEEDS=${FLOW_SEEDS:-"0"}
REAL_NAME=${REAL_NAME:-real}
DOWNLOAD=${DOWNLOAD:-1}
RESEARCH_CHECKOUT=${RESEARCH_CHECKOUT:-$(cd .. && pwd)/2026_volume_optimal_conformal}
REAL_OUT=eric_benchmark/results/$REAL_NAME

if [ -z "${PYTHON:-}" ]; then
    if [ -x .venv/bin/python ]; then
        PYTHON=.venv/bin/python
    else
        PYTHON=$(command -v python3 || command -v python)
    fi
fi
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHON RESEARCH_CHECKOUT TARGET BAND POINTS STEPS_PER_EPOCH EPOCHS NAME
export REAL_OUT REAL_SCHEMES CRITERIA FLOW_SEEDS

stamp() { date "+%Y-%m-%d %H:%M:%S"; }
count() { echo $#; }
has_stage() { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

cores=$(env -u OMP_NUM_THREADS nproc 2> /dev/null || getconf _NPROCESSORS_ONLN)
real_jobs() {
    # One process per task and transport; about 2 GB each.
    local jobs=${JOBS:-$cores}
    if [ -z "${JOBS:-}" ] && [ -r /proc/meminfo ]; then
        local by_memory=$(($(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) / 2500))
        [ "$by_memory" -lt "$jobs" ] && jobs=$by_memory
    fi
    [ "$jobs" -lt 1 ] && jobs=1
    echo "$jobs"
}

# Number of fits of each stage, for the plan.
n_seeds=$(count $SEEDS); n_dims=$(count $DIMS); n_criteria=$(count $CRITERIA)
n_band=$(($(count $FIRST_LAWS) * n_dims * n_seeds * n_criteria))
n_laws=$(($(count $OTHER_LAWS) * n_dims * n_seeds * n_criteria * $(count $SCHEMES)))
n_high=$((($(count $FIRST_LAWS) + $(count $OTHER_LAWS)) * $(count $HIGH_DIMS) * n_seeds * n_criteria * $(count $SCHEMES)))
n_real=$(($(count $TASKS) * $(count $FIT_SEEDS) * $(count $REAL_SCHEMES) * n_criteria * $(count $FLOW_SEEDS)))

plan() {
    echo "Stages: $STAGES"
    has_stage finish && echo "  finish     the missing fits of the first comparison (clusters, dense; only95, levels3, all; mean, logvolume; seeds 0 to 3)"
    has_stage band && echo "  band       $n_band fits: $FIRST_LAWS; d = $DIMS; seeds $SEEDS; criteria $CRITERIA; levels $TARGET +- $BAND"
    has_stage laws && echo "  laws       $n_laws fits: $OTHER_LAWS; d = $DIMS; seeds $SEEDS; criteria $CRITERIA; schemes $SCHEMES"
    has_stage real && echo "  real       $n_real fits: $TASKS; transports $FIT_SEEDS; schemes $REAL_SCHEMES; criteria $CRITERIA; flow seeds $FLOW_SEEDS"
    has_stage baselines && echo "  baselines  the nine methods of the Overleaf code on $(($(count $TASKS) * $(count $FIT_SEEDS))) transports"
    has_stage high && echo "  high       $n_high fits: all five laws; d = $HIGH_DIMS; seeds $SEEDS; criteria $CRITERIA; schemes $SCHEMES"
    echo "Fits that are finished are skipped."
}

real_table() {
    "$PYTHON" eric_benchmark/real_summary.py --results "$REAL_OUT" \
        --checkout "$RESEARCH_CHECKOUT" --write
}

if [ "${1:-}" = plan ]; then
    plan
    exit 0
fi
if [ "${1:-}" = status ]; then
    bash eric_benchmark/grid.sh status
    echo
    echo "$(find "$REAL_OUT/runs" -name "*.csv" 2> /dev/null | wc -l) real-data fits finished in $REAL_OUT."
    real_table
    exit 0
fi

failed=0
synthetic() {
    # The arguments are VARIABLE=value settings of grid.sh for this stage.
    echo
    echo "$(stamp)  stage $1"
    shift
    env "$@" bash eric_benchmark/grid.sh || failed=1
    export SKIP_TESTS=1                 # the unit tests have run once
}

real_fits() {
    local task=$1 fit_seed=$2 log=$REAL_OUT/logs/${1}_${2}.log
    echo "$(stamp)  start    $task $fit_seed"
    # shellcheck disable=SC2086
    if "$PYTHON" eric_benchmark/real.py --tasks "$task" --fit-seeds "$fit_seed" \
        --schemes $REAL_SCHEMES --criteria $CRITERIA --seeds $FLOW_SEEDS \
        --band "$BAND" --epochs "$EPOCHS" --steps-per-epoch "$STEPS_PER_EPOCH" \
        --points "$POINTS" --checkout "$RESEARCH_CHECKOUT" --out "$REAL_OUT/runs" \
        --save-flows "$REAL_OUT/flows" --threads 1 ${REAL_EXTRA:-} >> "$log" 2>&1; then
        echo "$(stamp)  done     $task $fit_seed"
    else
        echo "$task $fit_seed" >> "$REAL_OUT/failed.txt"
        echo "$(stamp)  FAILED   $task $fit_seed, see $log"
    fi
}
export -f real_fits stamp

real_stage() {
    echo
    echo "$(stamp)  stage real"
    if [ ! -f "$RESEARCH_CHECKOUT/research/python/transfer/real_repeated.py" ]; then
        echo "No checkout of the Overleaf repository at $RESEARCH_CHECKOUT."
        echo "Clone it there or set RESEARCH_CHECKOUT. The real stage was not run."
        failed=1
        return
    fi
    if ! "$PYTHON" -c "import pandas" 2> /dev/null; then
        echo "$PYTHON cannot import pandas, which the loaders of the Overleaf code need."
        failed=1
        return
    fi
    mkdir -p "$REAL_OUT/runs" "$REAL_OUT/logs" "$REAL_OUT/flows"
    rm -f "$REAL_OUT/failed.txt"
    local jobs fetch=""
    jobs=$(real_jobs)
    [ "$DOWNLOAD" = 1 ] && fetch="--download"
    {
        echo "date          $(stamp)"
        echo "host          $(hostname), $cores cores, $jobs transports at a time"
        echo "commit        $(git rev-parse HEAD 2> /dev/null || echo unknown)"
        echo "checkout      $RESEARCH_CHECKOUT at $(git -C "$RESEARCH_CHECKOUT" rev-parse HEAD 2> /dev/null || echo unknown)"
        "$PYTHON" -c "
import platform, numpy, scipy, torch, pandas
print('python       ', platform.python_version(), platform.system(), platform.machine())
print('packages      torch', torch.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'pandas', pandas.__version__)"
        echo "tasks         $TASKS"
        echo "transports    $FIT_SEEDS"
        echo "schemes       $REAL_SCHEMES, band $TARGET +- $BAND"
        echo "criteria      $CRITERIA"
        echo "flow seeds    $FLOW_SEEDS"
        echo "budget        $EPOCHS epochs x $STEPS_PER_EPOCH steps x $POINTS points"
        echo
    } | tee -a "$REAL_OUT/environment.txt"
    # One task at a time: three tasks share the electricity archive.
    echo "$(stamp)  loading the tasks, log in $REAL_OUT/logs/prepare.log"
    # shellcheck disable=SC2086
    if ! "$PYTHON" eric_benchmark/real.py --prepare-only $fetch --tasks $TASKS \
        --checkout "$RESEARCH_CHECKOUT" > "$REAL_OUT/logs/prepare.log" 2>&1; then
        tail -n 15 "$REAL_OUT/logs/prepare.log"
        echo "The tasks could not be loaded as in the archive. The real stage was not run."
        failed=1
        return
    fi
    cat "$REAL_OUT/logs/prepare.log"
    local list
    list=$(mktemp)
    for fit_seed in $FIT_SEEDS; do
        for task in $TASKS; do
            echo "$task $fit_seed" >> "$list"
        done
    done
    echo "$(stamp)  $n_real fits on $(wc -l < "$list") transports, $jobs at a time, results in $REAL_OUT"
    xargs -P "$jobs" -L 1 bash -c 'real_fits "$@"' _ < "$list"
    rm -f "$list"
    real_table
    if [ -s "$REAL_OUT/failed.txt" ]; then
        echo "$(wc -l < "$REAL_OUT/failed.txt") transports failed, listed in $REAL_OUT/failed.txt."
        failed=1
    fi
    if grep -qs "NOT as archived" "$REAL_OUT"/logs/*.log; then
        echo
        echo "Some transports fitted here do not have the archived fingerprint, so the"
        echo "archived columns of the table are for slightly different transports."
        echo "STAGES=baselines bash eric_benchmark/remaining.sh measures the methods of"
        echo "the Overleaf code on the transports of this machine."
    fi
}

baselines_stage() {
    echo
    echo "$(stamp)  stage baselines, log in $REAL_OUT/logs/baselines.log"
    mkdir -p "$REAL_OUT/logs"
    # shellcheck disable=SC2086
    "$PYTHON" eric_benchmark/real_baselines.py --tasks $TASKS --fit-seeds $FIT_SEEDS \
        --workers "$(real_jobs)" --checkout "$RESEARCH_CHECKOUT" \
        --out "$REAL_OUT/baselines" >> "$REAL_OUT/logs/baselines.log" 2>&1 || failed=1
    real_table
}

plan
for stage in $STAGES; do
    case $stage in
        finish) synthetic finish LAWS="clusters dense" DIMS="8 16" SEEDS="0 1 2 3" \
            SCHEMES="only95 levels3 all" CRITERIA="mean logvolume" ;;
        band) synthetic band LAWS="$FIRST_LAWS" DIMS="$DIMS" SEEDS="$SEEDS" \
            SCHEMES=band CRITERIA="$CRITERIA" ;;
        laws) synthetic laws LAWS="$OTHER_LAWS" DIMS="$DIMS" SEEDS="$SEEDS" \
            SCHEMES="$SCHEMES" CRITERIA="$CRITERIA" ;;
        high) synthetic high LAWS="$FIRST_LAWS $OTHER_LAWS" DIMS="$HIGH_DIMS" \
            SEEDS="$SEEDS" SCHEMES="$SCHEMES" CRITERIA="$CRITERIA" ;;
        real) real_stage ;;
        baselines) baselines_stage ;;
        *) echo "Unknown stage $stage"; failed=1 ;;
    esac
done

echo
echo "$(stamp)  finished"
if [ "$failed" -ne 0 ]; then
    echo "Some fits failed or a stage could not start. See the messages above, then"
    echo "call the script again: it only runs what is missing."
    exit 1
fi
