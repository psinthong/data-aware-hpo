#!/usr/bin/env bash
# Main study: baseline vs. SHM for every model, one Slurm job per (model, arm).
#
#   DATA=dataset/synthetic_traffic_10gb.csv TAG=10gb CONDA_ENV=ray_stable TIMESFM_ENV=ray_timesfm ./reproduce.sh
#   NODES=2 MODELS="dlinear_gluonts tide_gluonts patchtst_gluonts" DATA=... TAG=1gb1s ./reproduce.sh
#
# NODES=1 runs run_cell.sh (4 concurrent trials); NODES>1 runs run_cell_multinode.sh
# (NODES*4 concurrent). Optional: ACCOUNT, PARTITION, WALLTIME, ARMS, TRIALS (40),
# SEED (1234), HF_HUB_OFFLINE, DRY_RUN=1, and per-model config overrides such as
# TIMESFM_MODEL_CONFIG / CHRONOS2_MODEL_CONFIG (e.g. a local checkpoint on offline nodes).
# Results: main_study/results-$TAG[-n$NODES]/<model>/{baseline,shm}.csv; summarize with collect.py.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p logs
: "${DATA:?set DATA to the dataset CSV}" "${TAG:?set TAG, e.g. 10gb}" "${CONDA_ENV:?set CONDA_ENV}"
DATA="$(cd "$(dirname "$DATA")" && pwd)/$(basename "$DATA")"   # jobs cd elsewhere
NODES="${NODES:-1}"
MODELS="${MODELS:-dlinear_gluonts tide_gluonts patchtst_gluonts chronos2 timesfm}"
ARMS="${ARMS:-baseline shm}"
script=run_cell.sh root="results-$TAG"
(( NODES > 1 )) && script=run_cell_multinode.sh root="results-$TAG-n$NODES"
for m in $MODELS; do
  env="$CONDA_ENV"; [[ $m == timesfm ]] && env="${TIMESFM_ENV:?set TIMESFM_ENV for timesfm}"
  v="$(tr a-z A-Z <<< "$m")_MODEL_CONFIG"; mcfg="${!v:-}"
  for a in $ARMS; do
    cmd=(sbatch -N "$NODES" ${ACCOUNT:+-A "$ACCOUNT"} -p "${PARTITION:-gpu}" -t "${WALLTIME:-2:00:00}"
         -J "main-$m-$a-$TAG-n$NODES"
         --export="ALL,MODEL=$m,ARM=$a,DATA=$DATA,CONDA_ENV=$env,RESULT_ROOT=$root,TRIALS=${TRIALS:-40},SEED=${SEED:-1234}${mcfg:+,MODEL_CONFIG=$mcfg}"
         "$script")
    if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
  done
done
