#!/usr/bin/env bash
set -euo pipefail

# Edit this block for each run.
python_bin="python"
model="dlinear_gluonts"
data_path="dataset/synthetic_0p01gb.csv"
max_concurrent=1
num_trials=1
output_file="results/${model}/quickstart.csv"

USE_SHM=0
USE_ORDERED_SEARCH=0
LOG_SYS_USAGE=1
MEASURE_TIME=1

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

model_config="configs/${model}_experiment/example_model_config.json"
tune_config="configs/${model}_experiment/example_tune_config.json"

cmd=(
  "$python_bin" run_experiment.py
  --model "$model"
  --data "$data_path"
  --model_config "$model_config"
  --tune_config "$tune_config"
  --max_concurrent "$max_concurrent"
  --num_trials "$num_trials"
  --output_file "$output_file"
)

if [[ "$LOG_SYS_USAGE" == "1" ]]; then
  cmd+=(--log_sys_usage)
fi

if [[ "$MEASURE_TIME" == "1" ]]; then
  cmd+=(--time)
fi

if [[ "$USE_SHM" == "1" ]]; then
  cmd+=(--use_shm)
fi

if [[ "$USE_ORDERED_SEARCH" == "1" ]]; then
  cmd+=(--use_ordered_search)
fi

printf 'Running:'
printf ' %q' "${cmd[@]}"
printf '\n'

"${cmd[@]}"
