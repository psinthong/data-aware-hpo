#!/usr/bin/env bash
# Joins every non-head node in the allocation to the Ray cluster.
# Run under srun; rank 0 is the head and only waits.
# STUDY_DIR: inherited from sbatch_ordering.sh, else the current directory.
# Deliberately NOT derived from $0/BASH_SOURCE - Slurm runs a copy of the batch
# script from /var/spool/slurmd/, and srun tasks do not reliably resolve a
# script path either. Slurm sets the working directory to the submit directory,
# so running from the study directory makes $PWD correct.
STUDY_DIR="${STUDY_DIR:-$PWD}"
if [[ ! -f "$STUDY_DIR/activate_conda.sh" ]]; then
  echo "FATAL: STUDY_DIR=$STUDY_DIR is not the ordering_study directory." >&2
  echo "  Run from that directory, or export STUDY_DIR=/abs/path." >&2
  exit 1
fi
source "$STUDY_DIR/activate_conda.sh"
activate_conda "${CONDA_ENV:-ray_stable}" || exit 1

if [[ "${SLURM_PROCID}" -eq 0 ]]; then
  echo "[worker] rank 0 is the head node; nothing to start."
  sleep 15
else
  echo "[worker] rank ${SLURM_PROCID} joining ${HEAD_NODE}:${RAY_PORT}"
  ray start --address "${HEAD_NODE}:${RAY_PORT}" --num-cpus="${WORKER_CPUS:-8}" --block
fi
