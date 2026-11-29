#!/usr/bin/env bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 64
#SBATCH -t 12:00:00
#SBATCH -J pt-order
#SBATCH --signal=B:TERM@120
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#
# PatchTST ordering study: runs a MATCHED baseline/ordered pair inside one
# allocation, so both arms see the same nodes and the same GPUs.
#
# Override -N from the command line; see submit_all.sh. Parameters arrive via
# --export, e.g.
#   sbatch -N 2 -J pt-order-g4-n2 \
#     --export=ALL,N_GROUPS=4,SEED=1234,REP=0,DATA=/path/10gb.csv \
#     sbatch_ordering.sh
set -euo pipefail

N_GROUPS="${N_GROUPS:?set N_GROUPS (1, 2 or 4)}"
case "$N_GROUPS" in 1|2|4) ;; *) echo "N_GROUPS must be 1, 2 or 4 (got '$N_GROUPS')" >&2; exit 1 ;; esac
SEED="${SEED:-1234}"
REP="${REP:-0}"
DATA="${DATA:?set DATA to the dataset CSV}"
# ARMS arrives '+'-separated because --export values cannot contain spaces.
ARMS="${ARMS:-$(tr '+' ' ' <<< "${ARMS_SPEC:-baseline+ordered}")}"
export ARMS
CONDA_ENV="${CONDA_ENV:-ray_stable}"
CONDA_MODULE="${CONDA_MODULE:-Mamba}" 
export CONDA_ENV CONDA_MODULE

NODES="${SLURM_JOB_NUM_NODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
CONCURRENT="${CONCURRENT:-$(( NODES * GPUS_PER_NODE ))}"

# Trials default to 10 waves of work so that ordering has multiple dispatch
# rounds to act on. TRIALS_MODE=reproduce restores the original
# setup (trials == concurrency, a single wave) for comparison.
TRIALS_MODE="${TRIALS_MODE:-multiwave}"
if [[ "$TRIALS_MODE" == "reproduce" ]]; then
  TRIALS="${TRIALS:-$CONCURRENT}"
else
  TRIALS="${TRIALS:-40}"
fi

# ---------------------------------------------------------------------------
# STUDY_DIR - absolute path to this ordering_study directory.
# Slurm runs a COPY of this script from /var/spool/slurmd/job<id>/, so nothing
# self-referential ("$0", BASH_SOURCE) resolves to the checkout. Slurm does set
# the working directory to the submission directory, so submitting from the
# study directory makes SLURM_SUBMIT_DIR correct. Override if you submit from
# elsewhere:  STUDY_DIR=/abs/path/to/ordering_study in --export.
# ---------------------------------------------------------------------------
STUDY_DIR="${STUDY_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

if [[ ! -f "$STUDY_DIR/activate_conda.sh" ]]; then
  echo "FATAL: STUDY_DIR does not contain activate_conda.sh" >&2
  echo "  STUDY_DIR=$STUDY_DIR" >&2
  echo "  SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset}" >&2
  echo "  Submit from the ordering_study directory, or pass STUDY_DIR=... in --export." >&2
  exit 1
fi
export STUDY_DIR
echo "[env] STUDY_DIR=$STUDY_DIR"

# shellcheck source=activate_conda.sh
source "$STUDY_DIR/activate_conda.sh"
activate_conda "$CONDA_ENV" || exit 1
cd "$SLURM_SUBMIT_DIR"


export HEAD_NODE="$(hostname)"
export RAY_PORT="${RAY_PORT:-34567}"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_${USER}_${SLURM_JOB_ID}}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
rm -rf "$RAY_TMPDIR"; mkdir -p "$RAY_TMPDIR"

# Sweep tmpdirs left behind by earlier jobs that died before their trap ran.
# Node-local /tmp, our own files only, older than 6h so a concurrent job on the
# same node is never touched.
find /tmp -maxdepth 1 -name "ray_${USER}_*" -type d -user "$USER" -mmin +360 \
     -exec rm -rf {} + 2>/dev/null || true

# Teardown must run on EVERY exit path: normal completion, `set -e` aborts, and
# the SIGTERM Slurm sends 120s before the walltime (see --signal above).
# Without this a failed or timed-out job leaves RAY_TMPDIR behind on the node.
_CLEANED=0
cleanup() {
  (( _CLEANED )) && return 0
  _CLEANED=1
  echo "[cleanup] tearing down (exit=${1:-?})"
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

echo "=============================================================="
echo " PatchTST ordering study"
echo " job=$SLURM_JOB_ID nodes=$NODES concurrent=$CONCURRENT"
echo " groups=$N_GROUPS trials=$TRIALS (mode=$TRIALS_MODE) seed=$SEED rep=$REP"
echo " data=$DATA"
echo " head=$HEAD_NODE:$RAY_PORT  RAY_TMPDIR=$RAY_TMPDIR"
echo "=============================================================="

# Record where the object store actually landed - /dev/shm vs node-local disk
# changes the meaning of every ray_get_time_s in the results.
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

# Clients connect via HEAD_NODE/RAY_PORT plus _node_ip_address, matching
# slurm/head.sh + slurm/test_raytune.py and BaseRayTuneExperiment.init_ray().
# Cluster nodes may have multiple interfaces, so the node IP must be pinned; a bare
# address="auto" (or RAY_ADDRESS, which cannot carry _node_ip_address) fails.
echo "[ray] HEAD_NODE=$HEAD_NODE RAY_PORT=$RAY_PORT RAY_TMPDIR=$RAY_TMPDIR"

if ! ray status >/dev/null 2>&1; then
  echo "[ray] FATAL: head did not come up. Check that RAY_TMPDIR is writable:" >&2
  echo "      RAY_TMPDIR=$RAY_TMPDIR" >&2
  ls -ld "$RAY_TMPDIR" >&2 || true
  exit 1
fi

if (( NODES > 1 )); then
  echo "[ray] starting $((NODES - 1)) worker node(s)"
  srun --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 --overlap \
       "$STUDY_DIR/launch_workers.sh" &
  RAY_WORKERS_PID=$!
  sleep 30
fi

"$PYTHON_BIN" -c "
import os, ray, sys
ray.init(address=f\"{os.environ['HEAD_NODE']}:{os.environ['RAY_PORT']}\",
         _node_ip_address=os.environ['HEAD_NODE'])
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

export MODEL=patchtst_gluonts DATA N_GROUPS NODES CONCURRENT TRIALS SEED REP ARMS PYTHON_BIN
export RESULT_ROOT="${RESULT_ROOT:-results-ordering}"


set +e
bash "$STUDY_DIR/run_pair.sh"
RC=$?
set -e

echo "[done] exit=$RC"   # cleanup runs from the EXIT trap
exit $RC
