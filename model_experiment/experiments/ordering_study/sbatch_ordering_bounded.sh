#!/usr/bin/env bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 64
#SBATCH -t 04:00:00
#SBATCH -J pt-ord
#SBATCH --signal=B:TERM@120
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#
# ===========================================================================
# Bounded-cache ordering: does grouped dispatch reduce dataset-loading work?  (1, 2 or 4 nodes)
# ===========================================================================
#
# WHY THIS EXISTS SEPARATELY FROM sbatch_ordering.sh
#   One thing differs: DATA_CACHE_MAX_ENTRIES is exported before `ray start`, so
#   the DataCacheActor comes up with a bounded LRU. Everything downstream --
#   the arms, the cache reset, the verification, the result layout -- is the
#   existing run_pair.sh / reset_cache.py / verify_pair.py, called unmodified.
#
# WHAT IS BEING TESTED
#   DataCacheActor is unbounded by default: entries live until clear(). So the
#   number of CSV parses equals the number of distinct cache keys in BOTH arms,
#   and grouped dispatch cannot reduce load work no matter how it is scheduled.
#   That is why the earlier ordering runs found nothing -- there was nothing
#   there to find.
#
#   Bound the cache and dispatch order starts deciding the reload count:
#
#     DATA_CACHE_MAX_ENTRIES=1, 32 trials over 4 groups
#       ordered   -- 4 parses   (each group touched once, contiguously)
#       shm_only  -- ~24 parses (a re-parse on most key changes)
#
#   So the result is an INTERACTION, not a main effect:
#
#                | shm_only     | ordered   | prediction
#     -----------+--------------+-----------+---------------------------
#     unbounded  | 4 parses     | 4 parses  | null: arms within noise
#     bounded=1  | ~24 parses   | 4 parses  | ordered much faster
#
#   `unbounded` is the control. A speedup present in BOTH conditions is
#   evidence of something else (page cache, run order, noise), not of this.
#
#   The headline number is the per-arm count of trials with ray_cache_hit == 0,
#   printed at the end. It IS the parse count -- no extra instrumentation.
#
# USAGE  (submit twice, once per condition)
#   sbatch -J pt-ord-unbounded \
#     --export=ALL,DATA=$DATA,CONDA_ENV=$ENV,STUDY_DIR=$PWD,CACHE_MAX_ENTRIES=0 \
#     sbatch_ordering_bounded.sh
#   sbatch -J pt-ord-bounded \
#     --export=ALL,DATA=$DATA,CONDA_ENV=$ENV,STUDY_DIR=$PWD,CACHE_MAX_ENTRIES=1 \
#     sbatch_ordering_bounded.sh
# ===========================================================================
set -euo pipefail

DATA="${DATA:?set DATA to the dataset CSV}"
# 0 (or unset) = unbounded, today's behaviour. >0 = LRU capacity in entries.
CACHE_MAX_ENTRIES="${CACHE_MAX_ENTRIES:-0}"
N_GROUPS="${N_GROUPS:-4}"
TRIALS="${TRIALS:-32}"
SEED="${SEED:-1234}"
REP="${REP:-0}"
ARMS="${ARMS:-$(tr '+' ' ' <<< "${ARMS_SPEC:-shm_only+ordered}")}"
CONDA_ENV="${CONDA_ENV:-ray_stable}"
CONDA_MODULE="${CONDA_MODULE:-Mamba}"
export CONDA_ENV CONDA_MODULE

# Originally PatchTST-only; now selectable. Was hardcoded further down
# (export MODEL=patchtst_gluonts) -- moved up here alongside its dependent,
# CACHE_ACTOR, which must match the CACHE_ACTOR_NAME class attribute the
# chosen model's experiment file actually names its Ray actor after
# (models/*_experiment.py), or DataCacheActor.options(name=...) creates/reads
# the wrong actor silently.
MODEL="${MODEL:-patchtst_gluonts}"
case "$MODEL" in
  dlinear_gluonts)  DEFAULT_CACHE_ACTOR="DLinear_DataCache" ;;
  tide_gluonts)     DEFAULT_CACHE_ACTOR="TiDE_DataCache" ;;
  patchtst_gluonts) DEFAULT_CACHE_ACTOR="PatchTST_DataCache" ;;
  timesfm)          DEFAULT_CACHE_ACTOR="TimesFM_DataCache" ;;
  chronos2)         DEFAULT_CACHE_ACTOR="Chronos2_DataCache" ;;
  *) echo "FATAL: no known CACHE_ACTOR default for MODEL=$MODEL (add one above, or pass CACHE_ACTOR=... explicitly)" >&2; exit 1 ;;
esac
CACHE_ACTOR="${CACHE_ACTOR:-$DEFAULT_CACHE_ACTOR}"

# Node count comes from the allocation, so -N on the sbatch line is the single
# source of truth. Concurrency is one trial per GPU across the whole cluster.
NODES="${SLURM_JOB_NUM_NODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
CONCURRENT="${CONCURRENT:-$(( NODES * GPUS_PER_NODE ))}"

if (( CACHE_MAX_ENTRIES > 0 )); then
  STORE_LABEL="bounded${CACHE_MAX_ENTRIES}"
else
  STORE_LABEL="unbounded"
fi

STUDY_DIR="${STUDY_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ ! -f "$STUDY_DIR/activate_conda.sh" ]]; then
  echo "FATAL: STUDY_DIR does not contain activate_conda.sh" >&2
  echo "  STUDY_DIR=$STUDY_DIR" >&2
  echo "  Submit from the ordering_study directory, or pass STUDY_DIR=... ." >&2
  exit 1
fi
export STUDY_DIR
echo "[env] STUDY_DIR=$STUDY_DIR"

# shellcheck source=activate_conda.sh
source "$STUDY_DIR/activate_conda.sh"
activate_conda "$CONDA_ENV" || exit 1
cd "${SLURM_SUBMIT_DIR:-$STUDY_DIR}"

export HEAD_NODE="$(hostname)"
export RAY_PORT="${RAY_PORT:-34567}"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_${USER}_${SLURM_JOB_ID}}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
rm -rf "$RAY_TMPDIR"; mkdir -p "$RAY_TMPDIR"

find /tmp -maxdepth 1 -name "ray_${USER}_*" -type d -user "$USER" -mmin +360 \
     -exec rm -rf {} + 2>/dev/null || true

ME_DIR="$(cd "$STUDY_DIR/../.." && pwd)"
export RESULT_ROOT="${RESULT_ROOT:-results-ordering-${STORE_LABEL}}"
OUT_DIR="${ME_DIR}/${RESULT_ROOT}/g${N_GROUPS}/n${NODES}_c${CONCURRENT}/seed${SEED}_rep${REP}"
mkdir -p "$OUT_DIR"

_CLEANED=0
cleanup() {
  (( _CLEANED )) && return 0
  _CLEANED=1
  echo "[cleanup] tearing down (exit=${1:-?})"

  # Rescue Ray's per-trial error files BEFORE deleting RAY_TMPDIR. A trial that
  # dies outside the train function's try/except never calls tune.report, so it
  # leaves no CSV row and its only diagnosis is this file -- which the previous
  # run destroyed on teardown, leaving one lost trial unexplained.
  if [[ -n "${RAY_TMPDIR:-}" && -d "$RAY_TMPDIR" && -n "${OUT_DIR:-}" ]]; then
    local n=0
    while IFS= read -r ef; do
      cp "$ef" "${OUT_DIR}/trial_error_$(basename "$(dirname "$ef")").txt" 2>/dev/null && n=$((n+1))
    done < <(find "$RAY_TMPDIR" -name error.txt -type f 2>/dev/null)
    (( n > 0 )) && echo "[cleanup] preserved $n trial error file(s) in $OUT_DIR"
  fi

  if [[ -n "${RAY_WORKERS_PID:-}" ]]; then kill "$RAY_WORKERS_PID" 2>/dev/null || true; fi
  ray stop --force >/dev/null 2>&1 || true
  if [[ -n "${RAY_HEAD_PID:-}" ]]; then kill "$RAY_HEAD_PID" 2>/dev/null || true; fi
  if [[ -n "${RAY_TMPDIR:-}" && -d "$RAY_TMPDIR" ]]; then
    rm -rf "$RAY_TMPDIR" && echo "[cleanup] removed $RAY_TMPDIR"
  fi
}
trap 'cleanup $?' EXIT
trap 'echo "[cleanup] caught SIGTERM (walltime?)"; cleanup 143; exit 143' TERM
trap 'echo "[cleanup] caught SIGINT"; cleanup 130; exit 130' INT

# THE manipulation. Ray worker processes inherit the raylet's environment, and
# the raylet inherits this shell's, so exporting before `ray start` is what
# reaches DataCacheActor.__init__. Exporting it afterwards would not.
# Empty string means unbounded, which is the value the actor's default reads.
if (( CACHE_MAX_ENTRIES > 0 )); then
  export DATA_CACHE_MAX_ENTRIES="$CACHE_MAX_ENTRIES"
else
  unset DATA_CACHE_MAX_ENTRIES || true
fi

echo "=============================================================="
echo " PatchTST ordering PoC"
echo " job=$SLURM_JOB_ID nodes=$NODES concurrent=$CONCURRENT trials=$TRIALS groups=$N_GROUPS"
echo " cache=$STORE_LABEL (DATA_CACHE_MAX_ENTRIES=${DATA_CACHE_MAX_ENTRIES:-unset})"
echo " arms=$ARMS seed=$SEED rep=$REP"
echo " data=$DATA"
echo " head=$HEAD_NODE:$RAY_PORT  RAY_TMPDIR=$RAY_TMPDIR"
echo "=============================================================="
echo "[env] /dev/shm: $(df -h /dev/shm 2>/dev/null | tail -1 || echo unavailable)"
echo "[env] MemTotal: $(grep MemTotal /proc/meminfo 2>/dev/null || echo unknown)"

ray start --head \
  --node-ip-address="$HEAD_NODE" \
  --port="$RAY_PORT" \
  --dashboard-host="$HEAD_NODE" \
  --num-cpus="${HEAD_CPUS:-50}" \
  --block &
RAY_HEAD_PID=$!
sleep 25

if ! ray status >/dev/null 2>&1; then
  echo "[ray] FATAL: head did not come up. Check RAY_TMPDIR is writable:" >&2
  ls -ld "$RAY_TMPDIR" >&2 || true
  exit 1
fi

# Worker nodes join via the parent study's launch_workers.sh, used unmodified.
# It inherits DATA_CACHE_MAX_ENTRIES through srun --export=ALL, which matters:
# the cache actor may be placed on any node, so every raylet must carry the cap.
if (( NODES > 1 )); then
  echo "[ray] starting $((NODES - 1)) worker node(s)"
  srun --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 --overlap \
       "$STUDY_DIR/launch_workers.sh" &
  RAY_WORKERS_PID=$!

  # Poll rather than sleep-then-check-once. A fixed sleep raced with
  # activate_conda.sh's ray/gluonts/torch import check on a cold worker node
  # and lost (observed: job 6227297, worker never joined within 30s, whole job
  # aborted at 1m27s). Conda activation time on a node that hasn't run this
  # env recently is not bounded tightly enough for a single fixed wait.
  echo "[ray] waiting for $NODES node(s) to report GPUs (up to 180s)..."
  WORKER_WAIT_S="${WORKER_WAIT_S:-180}"
  waited=0
  while (( waited < WORKER_WAIT_S )); do
    sleep 5; waited=$((waited + 5))
    gpus_seen="$("$PYTHON_BIN" -c "
import os, ray
ray.init(address=f\"{os.environ['HEAD_NODE']}:{os.environ['RAY_PORT']}\",
         _node_ip_address=os.environ['HEAD_NODE'], ignore_reinit_error=True,
         log_to_driver=False)
print(int(ray.cluster_resources().get('GPU', 0)))
" 2>/dev/null || echo 0)"
    echo "[ray]   t+${waited}s: ${gpus_seen} GPUs visible (want $(( NODES * GPUS_PER_NODE )))"
    if (( gpus_seen >= NODES * GPUS_PER_NODE )); then
      echo "[ray] all worker nodes joined after ${waited}s"
      break
    fi
  done
fi

"$PYTHON_BIN" -c "
import os, ray, sys
ray.init(address=f\"{os.environ['HEAD_NODE']}:{os.environ['RAY_PORT']}\",
         _node_ip_address=os.environ['HEAD_NODE'], ignore_reinit_error=True)
r = ray.cluster_resources()
gpus = int(r.get('GPU', 0))
print(f'[ray] cluster resources: {r}')
expected = $NODES * $GPUS_PER_NODE
if gpus < expected:
    print(f'[ray] FATAL: saw {gpus} GPUs, expected {expected}. Aborting rather '
          f'than producing a mislabelled result.', file=sys.stderr)
    sys.exit(1)
print(f'[ray] OK: {gpus} GPUs visible')
"

export MODEL
export DATA N_GROUPS NODES CONCURRENT TRIALS SEED REP PYTHON_BIN CACHE_ACTOR

# MODEL_CONFIG raises num_batches_per_epoch so training is not negligible next
# to the ~97 s CSV parse. At the default 200 batches a trial trains for ~8 s, a
# 12:1 load-to-train ratio that inflates any load-side speedup; GluonTS samples
# a fixed number of windows per epoch, so training cost does NOT scale with
# dataset size and this ratio is purely a knob, not a property of the workload.
export MODEL_CONFIG="${MODEL_CONFIG:-$STUDY_DIR/bounded_model_config.json}"
echo "[bounded] MODEL_CONFIG=$MODEL_CONFIG"
"$PYTHON_BIN" -c "
import json,sys
c=json.load(open('$MODEL_CONFIG'))
print('[bounded] num_batches_per_epoch =', c.get('num_batches_per_epoch'),
      ' max_epochs =', c.get('max_epochs'))
" || { echo "[bounded] FATAL: unreadable MODEL_CONFIG" >&2; exit 1; }

# Whichever arm runs first warms the OS page cache by reading the CSV, which
# would otherwise hand a fixed advantage to the arm that runs second. Rotate by
# REP so a full cycle of repetitions balances it -- same convention run_pair.sh
# uses internally, applied here because this script drives the arms itself.
read -r -a ARM_ARRAY <<< "$ARMS"
N_ARMS=${#ARM_ARRAY[@]}
OFFSET=$(( REP % N_ARMS ))
ROTATED=()
for ((i = 0; i < N_ARMS; i++)); do
  ROTATED+=("${ARM_ARRAY[$(( (i + OFFSET) % N_ARMS ))]}")
done
echo "[bounded] rep=$REP -> arm order: ${ROTATED[*]}"
echo "[bounded] NOTE: page-cache balance needs the rep count to be a multiple of $N_ARMS"

# run_pair.sh is invoked once PER ARM rather than once with both, so the arms
# stay independently inspectable. It is used unmodified.
RC=0
for arm in "${ROTATED[@]}"; do
  echo
  echo "############ ARM=$arm  cache=$STORE_LABEL ############"

  # run_pair.sh's trailing verification compares every arm against baseline.csv,
  # which a single-arm invocation never produces, so it exits non-zero here.
  # Tolerate that, but only when the arm's CSV was actually written -- a
  # genuinely failed run must still fail the job.
  set +e
  ARMS="$arm" bash "$STUDY_DIR/run_pair.sh"
  arm_rc=$?
  set -e

  if [[ ! -s "${OUT_DIR}/${arm}.csv" ]]; then
    echo "[bounded] FATAL: arm '$arm' produced no results (exit=$arm_rc)" >&2
    RC=1
    break
  fi
  echo "[bounded] arm '$arm' completed (run_pair exit=$arm_rc, non-zero expected)"
done

# The real comparison. verify_pair.py's --baseline/--ordered are just the two
# CSVs to compare; --label-a/--label-b name them in the report.
if [[ $RC -eq 0 && -s "${OUT_DIR}/shm_only.csv" && -s "${OUT_DIR}/ordered.csv" ]]; then
  echo
  echo "[bounded] Verifying shm_only vs ordered..."
  "$PYTHON_BIN" "$STUDY_DIR/verify_pair.py" \
    --baseline "${OUT_DIR}/shm_only.csv" \
    --ordered  "${OUT_DIR}/ordered.csv" \
    --group-key freq \
    --label-a shm_only --label-b ordered \
    --report "${OUT_DIR}/verification_shm_only_vs_ordered.txt" || RC=1
fi

echo
echo "[bounded] ===== headline: CSV parses per arm (trials with ray_cache_hit == 0) ====="
"$PYTHON_BIN" - "$OUT_DIR" "$N_GROUPS" "$TRIALS" $ARMS <<'PY' || true
import sys
from pathlib import Path
import pandas as pd

out, n_groups, expect_trials = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
print(f"  {'arm':9s} {'trials':>7} {'parses':>7} {'train_s':>9} {'load_s':>9} "
      f"{'makespan':>9}  cold  complete")
for arm in sys.argv[4:]:
    csv = out / f"{arm}.csv"
    if not csv.exists():
        continue
    df = pd.read_csv(csv)
    hit = pd.to_numeric(df.get("ray_cache_hit"), errors="coerce")
    misses = int((hit == 0).sum())
    end = pd.to_numeric(df["timestamp"], errors="coerce")
    dur = pd.to_numeric(df["time_total_s"], errors="coerce")
    wall = end.max() - (end - dur).min()
    load = pd.to_numeric(df.get("load_dataset_time_s"), errors="coerce").sum()
    train = pd.to_numeric(df.get("train_model_time_s"), errors="coerce").mean()

    # Cold start, done correctly. verify_pair.py asks whether the EARLIEST
    # trial missed, which false-fails under concurrency: all trials in wave 1
    # request the same key, one performs the load and the others are recorded
    # as hits while blocked on it, so the earliest-starting trial is often a
    # hit even though the cache was stone cold. The sound test is that the arm
    # performed at least one load per distinct group.
    cold = "PASS" if misses >= n_groups else "FAIL"
    complete = "PASS" if len(df) == expect_trials else f"FAIL({len(df)}/{expect_trials})"
    print(f"  {arm:9s} {len(df):7d} {misses:7d} {train:9.1f} {load:9.1f} "
          f"{wall:9.1f}  {cold:4s}  {complete}")
print(f"\n  cold: at least n_groups={n_groups} loads. complete: all "
      f"{expect_trials} trials reported (a missing row = a trial that died "
      f"outside the train function; see trial_error_*.txt)")
PY

echo
echo "[bounded] Results in $OUT_DIR"
echo "[done] exit=$RC"
exit $RC
