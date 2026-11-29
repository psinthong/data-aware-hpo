#!/usr/bin/env bash
# Run one matched set of PatchTST runs (baseline + optimized, optionally a
# third attribution arm) inside a single Ray cluster.
#
# ARMS (in ARMS order; default "baseline ordered"):
#   baseline  : no flags          - original PatchTST, every trial loads the CSV itself
#   ordered   : --use_shm --use_ordered_search  - shared cache + grouped dispatch
#   shm_only  : --use_shm         - shared cache, random dispatch (attribution arm)
#
# All arms are handed the SAME --seed, so Ray Tune draws the same multiset of
# trial configurations for each; they differ only in the data path and dispatch
# order.
set -euo pipefail

MODEL="${MODEL:-patchtst_gluonts}"
DATA="${DATA:?set DATA to the dataset CSV}"
N_GROUPS="${N_GROUPS:?set N_GROUPS to 1, 2 or 4}"
# Sanity-check the value. `GROUPS` was used here originally, which bash silently
# ignores (it is a reserved array of the user's group IDs), so the script picked
# up a GID instead. Fail loudly on anything that is not a supported group count.
case "$N_GROUPS" in
  1|2|4) ;;
  *) echo "N_GROUPS must be 1, 2 or 4 (got '$N_GROUPS')" >&2; exit 1 ;;
esac
NODES="${NODES:?set NODES}"
CONCURRENT="${CONCURRENT:?set CONCURRENT}"
TRIALS="${TRIALS:?set TRIALS}"
SEED="${SEED:?set SEED}"
REP="${REP:-0}"
ARMS="${ARMS:-baseline ordered}"
RESULT_ROOT="${RESULT_ROOT:-results-ordering}"
CACHE_ACTOR="${CACHE_ACTOR:-PatchTST_DataCache}"
PYTHON_BIN="${PYTHON_BIN:-python}"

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
ME_DIR="$(cd "$STUDY_DIR/../.." && pwd)"
cd "$ME_DIR"

# Overridable so a variant study can supply its own configs without forking this
# script. With both unset they resolve exactly as before.
TUNE_CONFIG="${TUNE_CONFIG:-configs/${MODEL}_experiment/ordering_g${N_GROUPS}_tune_config.json}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/${MODEL}_experiment/example_model_config.json}"
[[ -f "$TUNE_CONFIG" ]]  || { echo "Missing tune config: $TUNE_CONFIG"  >&2; exit 1; }
[[ -f "$MODEL_CONFIG" ]] || { echo "Missing model config: $MODEL_CONFIG" >&2; exit 1; }
[[ -f "$DATA" ]]         || { echo "Missing dataset: $DATA"              >&2; exit 1; }

OUT_DIR="${RESULT_ROOT}/g${N_GROUPS}/n${NODES}_c${CONCURRENT}/seed${SEED}_rep${REP}"
mkdir -p "$OUT_DIR"

arm_flags() {
  case "$1" in
    baseline) printf '%s' "" ;;
    shm_only) printf '%s' "--use_shm" ;;
    ordered)  printf '%s' "--use_shm --use_ordered_search" ;;
    *) echo "Unknown arm: $1" >&2; exit 1 ;;
  esac
}

run_arm() {
  local arm="$1"
  read -r -a extra <<< "$(arm_flags "$arm")"

  echo
  echo "==================================================================="
  echo " ARM=$arm  flags='${extra[*]:-none}'"
  echo " groups=$N_GROUPS nodes=$NODES concurrent=$CONCURRENT"
  echo " trials=$TRIALS seed=$SEED rep=$REP"
  echo "==================================================================="

  # Start every arm from a cold dataset cache. Only the SHM arms populate it,
  # but resetting unconditionally keeps arm order irrelevant to correctness.
  "$PYTHON_BIN" "$STUDY_DIR/reset_cache.py" --actor-name "$CACHE_ACTOR" || true

  "$PYTHON_BIN" run_experiment.py \
    --model "$MODEL" \
    --data "$DATA" \
    --model_config "$MODEL_CONFIG" \
    --tune_config "$TUNE_CONFIG" \
    --max_concurrent "$CONCURRENT" \
    --num_trials "$TRIALS" \
    --seed "$SEED" \
    --log_sys_usage \
    --time \
    ${extra[@]+"${extra[@]}"} \
    --output_file "${OUT_DIR}/${arm}.csv"
}

# Rotate arm order by repetition. Whichever arm runs first leaves the CSV in the
# OS page cache, which would otherwise hand a fixed advantage to every later
# arm. Rotating over a full cycle of repetitions balances it.
read -r -a ARM_ARRAY <<< "$ARMS"
N_ARMS=${#ARM_ARRAY[@]}
OFFSET=$(( REP % N_ARMS ))
ROTATED=()
for ((i = 0; i < N_ARMS; i++)); do
  ROTATED+=("${ARM_ARRAY[$(( (i + OFFSET) % N_ARMS ))]}")
done
echo "[run_pair] rep=$REP arms=$N_ARMS -> order: ${ROTATED[*]}"
echo "[run_pair] NOTE: page-cache balance requires REPS to be a multiple of $N_ARMS"

for arm in "${ROTATED[@]}"; do
  run_arm "$arm"
done

"$PYTHON_BIN" "$STUDY_DIR/reset_cache.py" --actor-name "$CACHE_ACTOR" || true

echo
echo "[run_pair] Verifying arms drew identical trial sets..."
RC=0
for other in "${ARM_ARRAY[@]}"; do
  [[ "$other" == "baseline" ]] && continue
  echo "--- baseline vs ${other} ---"
  "$PYTHON_BIN" "$STUDY_DIR/verify_pair.py" \
    --baseline "${OUT_DIR}/baseline.csv" \
    --ordered  "${OUT_DIR}/${other}.csv" \
    --group-key freq \
    --label-a baseline --label-b "$other" \
    --report "${OUT_DIR}/verification_baseline_vs_${other}.txt" || RC=1
done

echo "[run_pair] Done. Results in ${OUT_DIR}"
exit $RC
