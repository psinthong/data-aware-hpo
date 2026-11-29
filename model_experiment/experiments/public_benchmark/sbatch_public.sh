#!/usr/bin/env bash
#SBATCH -p gpu-devel
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 2:00:00
#SBATCH -J public-bench
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#
# Slurm wrapper for run_public.py: one model x one dataset x one arm. Each arm
# gets its own job (cold node each, as in main_study) so neither arm inherits
# the other's warm caches. reproduce.sh submits the full matrix.
#
# Required env: MODEL, DATASET, DATA_PATH (CSV or dir), CONDA_ENV.
# Optional env: MODEL_CONFIG, HF_HUB_OFFLINE, TRIALS (40), CONCURRENT (4),
# SEED (1234), HORIZON (96), ARM (both|baseline|shm), RESULT_ROOT.
set -euo pipefail

MODEL="${MODEL:?set MODEL to a MODEL_REGISTRY key}"
DATASET="${DATASET:?set DATASET to ETTm1, ECL or Traffic}"
DATA_PATH="${DATA_PATH:?set DATA_PATH to the dir holding the TSLib CSVs}"
CONDA_ENV="${CONDA_ENV:?set CONDA_ENV (the ray_timesfm env for timesfm)}"

# Slurm runs a copy of this script from its spool dir, so locate the checkout
# via the submit dir (same as main_study/run_cell.sh).
STUDY_DIR="${STUDY_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$STUDY_DIR/../ordering_study/activate_conda.sh"
activate_conda "$CONDA_ENV" || exit 1
mkdir -p "$STUDY_DIR/logs"

# On offline compute nodes pass HF_HUB_OFFLINE=1 and a MODEL_CONFIG whose
# model_id points at a local checkpoint (timesfm, chronos2).
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
FLAGS=()
[[ -n "${MODEL_CONFIG:-}" ]] && FLAGS+=(--model_config "$MODEL_CONFIG")

"$PYTHON_BIN" "$STUDY_DIR/run_public.py" ${FLAGS[@]+"${FLAGS[@]}"} \
  --model "$MODEL" --dataset "$DATASET" --data_path "$DATA_PATH" \
  --arm "${ARM:-both}" --num_trials "${TRIALS:-40}" --max_concurrent "${CONCURRENT:-4}" \
  --seed "${SEED:-1234}" --horizon "${HORIZON:-96}" \
  --output_dir "$STUDY_DIR/${RESULT_ROOT:-results-public}"
