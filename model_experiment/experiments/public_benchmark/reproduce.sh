#!/usr/bin/env bash
# Public-benchmark matrix: every model x dataset x arm as its own Slurm job.
#
#   DATA_PATH=/data/tslib CONDA_ENV=ray_stable TIMESFM_ENV=ray_timesfm [ACCOUNT=...] ./reproduce.sh
#   DRY_RUN=1 ...                          # print the sbatch lines only
#   TIMESFM_MODEL_CONFIG=... CHRONOS2_MODEL_CONFIG=...   # optional per-model overrides
#   # when all jobs finish, per model/dataset:  python run_public.py --model M --dataset D --arm check
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
: "${DATA_PATH:?set DATA_PATH to the dir holding the TSLib CSVs}" "${CONDA_ENV:?set CONDA_ENV}"
MODELS="${MODELS:-patchtst_gluonts dlinear_gluonts tide_gluonts timesfm chronos2}"
DATASETS="${DATASETS:-ETTm1 ECL Traffic}"
for m in $MODELS; do
  env="$CONDA_ENV"; [[ $m == timesfm ]] && env="${TIMESFM_ENV:?set TIMESFM_ENV for timesfm}"
  v="$(tr a-z A-Z <<< "$m")_MODEL_CONFIG"; mcfg="${!v:-}"
  for d in $DATASETS; do for a in baseline shm; do
    cmd=(sbatch ${ACCOUNT:+-A "$ACCOUNT"} -J "public-$d-$m-$a"
         --export="ALL,MODEL=$m,DATASET=$d,ARM=$a,CONDA_ENV=$env${mcfg:+,MODEL_CONFIG=$mcfg}" sbatch_public.sh)
    if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
  done; done
done
