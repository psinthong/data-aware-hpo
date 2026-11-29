#!/usr/bin/env bash
#SBATCH -p gpu-devel
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 2:00:00
#SBATCH -J main-cell
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#
# ===========================================================================
# One main-study cell: one model, one arm (baseline or SHM), one dataset size.
# ===========================================================================
# Each (model, arm) pair is its own job -- not bundled -- so a single slow
# cell hitting the walltime doesn't cost the others, and neither arm inherits
# the other's warm caches. reproduce.sh submits the full matrix.
#
# Required env: MODEL (a MODEL_REGISTRY key), ARM (baseline|shm), DATA,
# CONDA_ENV. Optional: CONCURRENT (4), TRIALS (40), SEED (1234), RESULT_ROOT.
#
#   sbatch -J main-dlinear_gluonts-baseline \
#     --export=ALL,MODEL=dlinear_gluonts,ARM=baseline,DATA=$DATA,CONDA_ENV=$ENV \
#     run_cell.sh
# ===========================================================================
set -euo pipefail

MODEL="${MODEL:?set MODEL to a MODEL_REGISTRY key}"
ARM="${ARM:?set ARM to baseline or shm}"
case "$ARM" in baseline|shm) ;; *) echo "ARM must be baseline or shm (got '$ARM')" >&2; exit 1 ;; esac
DATA="${DATA:?set DATA to the dataset CSV}"
CONDA_ENV="${CONDA_ENV:?set CONDA_ENV to the conda env path}"
CONCURRENT="${CONCURRENT:-4}"
TRIALS="${TRIALS:-40}"
SEED="${SEED:-1234}"
RESULT_ROOT="${RESULT_ROOT:-results-main10gb}"
MODEL_CONFIG="${MODEL_CONFIG:-}"

# timesfm/chronos2 default to HF Hub ids. On compute nodes without internet,
# pass MODEL_CONFIG pointing model_id at a pre-downloaded checkpoint and
# HF_HUB_OFFLINE=1 so no incidental Hub ping hangs the job.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
# Shard the SHM cache actor by data key (models/*_experiment.py) -- main_study
# has no bounded-cache capacity semantics to disturb, unlike ordering_study,
# which does not set this.
export DATA_CACHE_SHARD_BY_KEY="${DATA_CACHE_SHARD_BY_KEY-1}"  # pass DATA_CACHE_SHARD_BY_KEY= (empty) to disable

# NOT derived from $0/BASH_SOURCE: Slurm runs a COPY of this script from
# /var/spool/slurmd/job<id>/, so anything self-referential resolves to that
# spool directory, not the checkout (this broke the first submission of
# every job in this catalogue -- activate_conda.sh was "not found" because
# the path pointed at /var/spool/slurmd/.../../ordering_study/, which does
# not exist). Slurm does set SLURM_SUBMIT_DIR to the real submission
# directory; same pattern as sbatch_ordering.sh / sbatch_poc.sh.
SCRIPT_DIR="${STUDY_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
STUDY_DIR="$SCRIPT_DIR"
# ordering_study/activate_conda.sh is generic (not ordering-specific) and
# already proven on the cluster; reused rather than re-implementing the conda
# hook-plus-PATH dance a second time. main_study/ and ordering_study/ are
# siblings under experiments/.
ACTIVATE="$SCRIPT_DIR/../ordering_study/activate_conda.sh"
if [[ ! -f "$ACTIVATE" ]]; then
  echo "FATAL: cannot find activate_conda.sh at $ACTIVATE" >&2
  echo "  SCRIPT_DIR=$SCRIPT_DIR" >&2
  echo "  SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset}" >&2
  echo "  Submit from the main_study directory, or pass STUDY_DIR=... in --export." >&2
  exit 1
fi
# shellcheck source=../ordering_study/activate_conda.sh
source "$ACTIVATE"
# activate_conda's function takes an env NAME (conda activate <name>) in its
# usual call sites; conda activate also accepts an absolute prefix path,
# which is what CONDA_ENV is here.
activate_conda "$CONDA_ENV" || exit 1

ME_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ME_DIR"

OUT_DIR="${STUDY_DIR}/${RESULT_ROOT}/${MODEL}"
mkdir -p "$OUT_DIR" "$STUDY_DIR/logs"

FLAGS=()
[[ "$ARM" == "shm" ]] && FLAGS+=(--use_shm)
if [[ -n "$MODEL_CONFIG" ]]; then
  [[ -f "$MODEL_CONFIG" ]] || { echo "FATAL: MODEL_CONFIG set but not found: $MODEL_CONFIG" >&2; exit 1; }
  FLAGS+=(--model_config "$MODEL_CONFIG")
fi

echo "=============================================================="
echo " main-study cell: model=$MODEL arm=$ARM"
echo " data=$DATA concurrent=$CONCURRENT trials=$TRIALS seed=$SEED"
echo " conda_env=$CONDA_ENV"
echo " model_config=${MODEL_CONFIG:-<default>}"
echo " HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
echo " output=${OUT_DIR}/${ARM}.csv"
echo "=============================================================="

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
