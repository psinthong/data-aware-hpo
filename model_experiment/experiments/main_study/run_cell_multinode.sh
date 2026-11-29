#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 64
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#
# ===========================================================================
# One main-study cell, multi-node (2 or 4 nodes / 8 or 16 concurrent trials).
# ===========================================================================
# Multi-node sibling of run_cell.sh: -N comes from the sbatch invocation
# (reproduce.sh passes NODES), and it stands up a multi-node Ray cluster
# before calling run_experiment.py, using the same bootstrap as
# ordering_study/sbatch_ordering_bounded.sh (activate_conda.sh +
# launch_workers.sh, reused unmodified).
#
# Required env: MODEL, ARM (baseline|shm), DATA, CONDA_ENV. Optional:
# CONCURRENT (defaults to NODES*4), TRIALS (40), SEED (1234), RESULT_ROOT,
# MODEL_CONFIG. RESULT_ROOT must be distinct per node count -- unlike the
# ordering_study pipeline, this script's OUT_DIR does not include a node-count
# subdirectory (matching run_cell.sh's own flat layout), so two node counts
# sharing one RESULT_ROOT would overwrite each other's baseline/shm.csv.
#
#   sbatch -N 2 -p gpu-devel -t 2:00:00 -J main-dlinear-baseline-1gb1s-n2 \
#     --export=ALL,MODEL=dlinear_gluonts,ARM=baseline,DATA=$DATA,CONDA_ENV=$ENV,RESULT_ROOT=results-main1gb1s-dlinear-n2 \
#     run_cell_multinode.sh
# ===========================================================================
set -euo pipefail

MODEL="${MODEL:?set MODEL to a MODEL_REGISTRY key}"
ARM="${ARM:?set ARM to baseline or shm}"
case "$ARM" in baseline|shm) ;; *) echo "ARM must be baseline or shm (got '$ARM')" >&2; exit 1 ;; esac
DATA="${DATA:?set DATA to the dataset CSV}"
CONDA_ENV="${CONDA_ENV:?set CONDA_ENV to the conda env path}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
NODES="${SLURM_JOB_NUM_NODES:-1}"
CONCURRENT="${CONCURRENT:-$(( NODES * GPUS_PER_NODE ))}"
TRIALS="${TRIALS:-40}"
SEED="${SEED:-1234}"
RESULT_ROOT="${RESULT_ROOT:?set RESULT_ROOT, distinct per node count}"
MODEL_CONFIG="${MODEL_CONFIG:-}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"   # 1 on offline compute nodes, see run_cell.sh
# Shard the SHM cache actor by data key (models/*_experiment.py) -- main_study
# has no bounded-cache capacity semantics to disturb, unlike ordering_study,
# which does not set this. Matters most here: more nodes means more
# concurrent requests to the same actor if left unsharded.
export DATA_CACHE_SHARD_BY_KEY="${DATA_CACHE_SHARD_BY_KEY-1}"  # pass DATA_CACHE_SHARD_BY_KEY= (empty) to disable

# Same not-$0/$BASH_SOURCE caveat as run_cell.sh: Slurm runs a copy of this
# script from /var/spool/slurmd/, so anything self-referential resolves
# there, not the checkout. SLURM_SUBMIT_DIR is the real submission directory.
SCRIPT_DIR="${STUDY_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
STUDY_DIR="$SCRIPT_DIR"
# The generic Ray-bootstrap helpers live in ordering_study/, proven there,
# not ordering-specific (activate_conda.sh takes any env name;
# launch_workers.sh only needs STUDY_DIR/HEAD_NODE/RAY_PORT/CONDA_ENV).
ORDERING_DIR="$SCRIPT_DIR/../ordering_study"
if [[ ! -f "$ORDERING_DIR/activate_conda.sh" ]]; then
  echo "FATAL: cannot find activate_conda.sh at $ORDERING_DIR" >&2
  echo "  SCRIPT_DIR=$SCRIPT_DIR  SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset}" >&2
  echo "  Submit from the main_study directory, or pass STUDY_DIR=... in --export." >&2
  exit 1
fi
# shellcheck source=../ordering_study/activate_conda.sh
source "$ORDERING_DIR/activate_conda.sh"
activate_conda "$CONDA_ENV" || exit 1

ME_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

export HEAD_NODE="$(hostname)"
export RAY_PORT="${RAY_PORT:-34567}"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_${USER}_${SLURM_JOB_ID}}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
rm -rf "$RAY_TMPDIR"; mkdir -p "$RAY_TMPDIR"
find /tmp -maxdepth 1 -name "ray_${USER}_*" -type d -user "$USER" -mmin +360 \
     -exec rm -rf {} + 2>/dev/null || true

OUT_DIR="${ME_DIR}/${RESULT_ROOT}/${MODEL}"
mkdir -p "$OUT_DIR" "$STUDY_DIR/logs"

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
echo " main-study cell (multi-node): model=$MODEL arm=$ARM"
echo " job=$SLURM_JOB_ID nodes=$NODES concurrent=$CONCURRENT trials=$TRIALS seed=$SEED"
echo " conda_env=$CONDA_ENV"
echo " model_config=${MODEL_CONFIG:-<default>}"
echo " data=$DATA"
echo " head=$HEAD_NODE:$RAY_PORT  RAY_TMPDIR=$RAY_TMPDIR"
echo " output=${OUT_DIR}/${ARM}.csv"
echo "=============================================================="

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

if (( NODES > 1 )); then
  echo "[ray] starting $((NODES - 1)) worker node(s)"
  srun --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 --overlap \
       --export=ALL,STUDY_DIR="$ORDERING_DIR",CONDA_ENV="$CONDA_ENV",HEAD_NODE="$HEAD_NODE",RAY_PORT="$RAY_PORT" \
       "$ORDERING_DIR/launch_workers.sh" &
  RAY_WORKERS_PID=$!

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

cd "$ME_DIR"

FLAGS=()
[[ "$ARM" == "shm" ]] && FLAGS+=(--use_shm)
if [[ -n "$MODEL_CONFIG" ]]; then
  [[ -f "$MODEL_CONFIG" ]] || { echo "FATAL: MODEL_CONFIG set but not found: $MODEL_CONFIG" >&2; exit 1; }
  FLAGS+=(--model_config "$MODEL_CONFIG")
fi

"$PYTHON_BIN" -c "import torch; print('[env] CUDA visible devices:', torch.cuda.device_count())"

"$PYTHON_BIN" run_experiment.py \
  --model "$MODEL" \
  --data "$DATA" \
  --max_concurrent "$CONCURRENT" \
  --num_trials "$TRIALS" \
  --seed "$SEED" \
  --time --log_sys_usage \
  ${FLAGS[@]+"${FLAGS[@]}"} \
  --output_file "${OUT_DIR}/${ARM}.csv"

echo "[done] wrote ${OUT_DIR}/${ARM}.csv and ${OUT_DIR}/summary_${ARM}.csv"
