#!/usr/bin/env bash
# Submit the ordering study.
#
# Default: 3 sets, one per node count, pairing nodes with data groups:
#
#     set 1:  1 node   ( 4 concurrent)  x  1 data group
#     set 2:  2 nodes  ( 8 concurrent)  x  2 data groups
#     set 3:  4 nodes  (16 concurrent)  x  4 data groups
#
# Each submission runs every arm (default: baseline + ordered) in one allocation.
#
#   ./submit_all.sh                      # the 3 sets above
#   DRY_RUN=1 ./submit_all.sh            # print without submitting
#   REPS=2 ./submit_all.sh               # 2 repetitions -> 6 jobs
#   ARMS="baseline shm_only ordered" ./submit_all.sh   # add attribution arm
#   SETS="1:4 2:4 4:4" ./submit_all.sh   # hold groups at 4, vary nodes only
#   SETS="1:1 1:2 1:4" ./submit_all.sh   # hold nodes at 1, vary groups only
#
# NOTE ON THE DEFAULT: pairing nodes with groups varies both at once, so a
# difference between sets cannot be attributed to grouping rather than to
# concurrency. That is acceptable for a preliminary demonstration, but if the
# claim is specifically about trial grouping, add a second series holding one
# factor fixed (see the SETS examples above).
set -euo pipefail

SETS="${SETS:-1:1 2:2 4:4}"          # nodes:groups
REPS="${REPS:-1}"
BASE_SEED="${BASE_SEED:-1234}"
DATA="${DATA:?set DATA to the dataset CSV}"
ARMS="${ARMS:-baseline ordered}"
TRIALS_MODE="${TRIALS_MODE:-multiwave}"
TRIALS="${TRIALS:-}"
ACCOUNT="${ACCOUNT:-}"                 # optional Slurm -A
PARTITION="${PARTITION:-gpu}"
WALLTIME="${WALLTIME:-12:00:00}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"   # 1 = skip cells whose verification already PASSED
RESULT_ROOT="${RESULT_ROOT:-results-ordering}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"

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

# Slurm resolves -o/-e at submission time and FAILS the job if the directory
# does not exist. Create it before any sbatch call.
mkdir -p "$(pwd)/logs"
N_ARMS=$(set -- $ARMS; echo $#)

if (( REPS % N_ARMS != 0 )); then
  echo "WARNING: REPS=$REPS is not a multiple of the arm count ($N_ARMS)." >&2
  echo "         Arm order rotates per repetition to balance the OS page cache;" >&2
  echo "         an incomplete cycle leaves that advantage unbalanced." >&2
fi

count=0
for rep in $(seq 0 $(( REPS - 1 ))); do
  # One seed per repetition. All arms within a job share it, so they draw
  # identical trials; different reps draw different trials, making the
  # repetitions genuine replicates rather than reruns of one draw.
  seed=$(( BASE_SEED + rep ))
  for spec in $SETS; do
    n="${spec%%:*}"; g="${spec##*:}"
    job="pt-ord-n${n}-g${g}-r${rep}"

    # Resume support: a cell is complete when its verification report exists and
    # says PASSED. Lets a partially finished matrix be re-submitted safely.
    if [[ "$SKIP_EXISTING" == "1" ]]; then
      conc=$(( n * GPUS_PER_NODE ))
      vfile="${STUDY_DIR}/../../${RESULT_ROOT}/g${g}/n${n}_c${conc}/seed${seed}_rep${rep}/verification_baseline_vs_ordered.txt"
      if [[ -f "$vfile" ]] && grep -q "RESULT: PASSED" "$vfile"; then
        echo "SKIP (already passed): g${g} n${n} seed${seed} rep${rep}"
        continue
      fi
    fi
    exports="ALL,N_GROUPS=${g},SEED=${seed},REP=${rep},DATA=${DATA}"
    arms_spec="${ARMS// /+}"
    exports="${exports},TRIALS_MODE=${TRIALS_MODE},ARMS_SPEC=${arms_spec}"
    exports="${exports},STUDY_DIR=${STUDY_DIR}"
    [[ -n "${CONDA_MODULE:-}" ]] && exports="${exports},CONDA_MODULE=${CONDA_MODULE}"
    [[ -n "${CONDA_SH:-}" ]] && exports="${exports},CONDA_SH=${CONDA_SH}"
    [[ -n "${CONDA_ENV:-}" ]] && exports="${exports},CONDA_ENV=${CONDA_ENV}"
    [[ -n "$TRIALS" ]] && exports="${exports},TRIALS=${TRIALS}"
    cmd=(sbatch -N "$n" -J "$job" ${ACCOUNT:+-A "$ACCOUNT"} -t "$WALLTIME" -p "$PARTITION"
         --export="$exports" "$STUDY_DIR/sbatch_ordering.sh")
    if [[ "$DRY_RUN" == "1" ]]; then
      printf 'WOULD RUN: %s\n' "${cmd[*]}"
    else
      "${cmd[@]}"
    fi
    count=$(( count + 1 ))
  done
done

echo
if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY RUN - nothing was submitted. $count job(s) would be submitted."
  echo "Re-run without DRY_RUN=1 to submit for real."
else
  echo "SUBMITTED $count job(s)   partition=$PARTITION  sets={$SETS}  reps=$REPS  arms={$ARMS}"
  echo "Check with:  squeue -u $USER"
fi
echo "Each job runs all arms in one allocation."
echo "Collect with:  python collect_results.py --root results-ordering"
