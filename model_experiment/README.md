# Model Experiment Reference

This document is the deeper reference for the model experiment framework.
For a step-by-step first run, start with the repository-level [README.md](../README.md).

## Environment Setup (Required)

Create and activate a Python environment before running any script.

On your cluster, run:

~~~bash
conda create -n ray_stable python=3.10.19 -y
conda activate ray_stable
python -m pip install --upgrade pip
pip install -r ../requirements.txt
~~~

Notes:
- [start.sh](start.sh) uses conda activate ray_stable.
- Dependencies are kept in the repository-level [requirements.txt](../requirements.txt).
- If you change environment name, update [start.sh](start.sh) accordingly.

## 1. Quick Start with start.sh

Edit the 3 main variables in [start.sh](start.sh):

~~~bash
model="chronos2"
dataSize=1
max_concurrent=1
~~~

Then submit:

~~~bash
sbatch start.sh
~~~

### Supported values

- model:
  - tide
  - tide_gluonts
  - dlinear
  - dlinear_gluonts
  - patchtst
  - patchtst_gluonts
  - timesfm
  - chronos2
- dataSize:
  - 1, 5, 10, 20 (GB)
- max_concurrent:
  - 1, 2, 4

## 2. What start.sh actually passes to Python

The main run block in [start.sh](start.sh) resolves paths like this:

~~~bash
python run_experiment.py \
  --model $model \
  --data /project/lt200238-tsfm/Daveza/dataset/synthetic_traffic_${dataSize}gb.csv \
  --model_config configs/${model}_experiment/example_model_config.json \
  --tune_config configs/${model}_experiment/example_tune_config.json \
  --max_concurrent $max_concurrent \
  --time \
  --log_sys_usage
~~~

Important notes:
- Your config directory must follow this naming rule: configs/<model>_experiment/.
- max_concurrent from CLI overrides max_concurrent_trials in tune config.
- If you use alias keys ending with _experiment, set --model_config and --tune_config explicitly.

## 3. CLI Argument Meanings (--...)

Use double hyphen for long options, for example --data (not -data).

| Argument | Meaning | Required | Default behavior |
|---|---|---|---|
| --model | Model key to run. Must exist in the parser choices/model map. | Yes | No default. Primary keys: tide, tide_gluonts, dlinear, dlinear_gluonts, patchtst, patchtst_gluonts, timesfm, chronos2. |
| --data | Path to input dataset file (CSV/NPZ depending on model implementation). Relative paths are resolved from repository root. | Yes | No default. Must point to an existing file. |
| --model_config | Path to fixed model parameters JSON. | No | If omitted, uses configs/<model>_experiment/example_model_config.json |
| --tune_config | Path to tune/search-space JSON. | No | If omitted, uses configs/<model>_experiment/example_tune_config.json |
| --max_concurrent | Max number of concurrent Ray Tune trials. | No | If omitted, uses max_concurrent_trials from tune config (fallback 1) |
| --num_trials | Total number of trials to run. | No | If omitted, uses num_samples from tune config |
| --output_file | Path for detailed result CSV. | No | If omitted, results are printed but not saved |
| --log_sys_usage | Enable system usage metrics collection (perf/* columns) and include perf summary aggregation. | No | False if not provided |
| --time | Measure total end-to-end experiment runtime in launcher and write total time fields to summary output. | No | False if not provided |
| --use_shm | Use SHM-backed GluonTS dataset loading with Ray actor caching. | No | False if not provided |
| --use_ordered_search | Use OrderByParamSearch and read ordered_search from tune config. | No | False if not provided |

### How these flags affect output files

- --time only:
  - Adds formatted time output and total experiment time fields in summary.
  - Excludes perf/* columns from detailed output.
- --log_sys_usage only:
  - Keeps performance metrics columns and perf summary metrics.
- --time and --log_sys_usage together:
  - Keeps all output columns.
- Neither flag:
  - Writes normal results with available fields.

## 4. Model keys and where to configure each model

The active model registry is in [experiment_registry.py](experiment_registry.py).

| Model key (--model) | Experiment file | Config directory |
|---|---|---|
| tide | [models/tide_experiment/tide_experiment.py](models/tide_experiment/tide_experiment.py) | [configs/tide_experiment](configs/tide_experiment) |
| tide_gluonts | [models/tide_gluonts_experiment/tide_gluonts_experiment.py](models/tide_gluonts_experiment/tide_gluonts_experiment.py) | [configs/tide_gluonts_experiment](configs/tide_gluonts_experiment) |
| dlinear | [models/dlinear_experiment/dlinear_experiment.py](models/dlinear_experiment/dlinear_experiment.py) | [configs/dlinear_experiment](configs/dlinear_experiment) |
| dlinear_gluonts | [models/dlinear_gluonts_experiment/dlinear_gluonts_experiment.py](models/dlinear_gluonts_experiment/dlinear_gluonts_experiment.py) | [configs/dlinear_gluonts_experiment](configs/dlinear_gluonts_experiment) |
| patchtst | [models/patchtst_experiment/patchtst_experiment.py](models/patchtst_experiment/patchtst_experiment.py) | [configs/patchtst_experiment](configs/patchtst_experiment) |
| patchtst_gluonts | [models/patchtst_gluonts_experiment/patchtst_gluonts_experiment.py](models/patchtst_gluonts_experiment/patchtst_gluonts_experiment.py) | [configs/patchtst_gluonts_experiment](configs/patchtst_gluonts_experiment) |
| timesfm | [models/timesfm_experiment/timesfm_experiment.py](models/timesfm_experiment/timesfm_experiment.py) | [configs/timesfm_experiment](configs/timesfm_experiment) |
| chronos2 | [models/chronos2_experiment/chronos2_experiment.py](models/chronos2_experiment/chronos2_experiment.py) | [configs/chronos2_experiment](configs/chronos2_experiment) |

Each config directory should contain:
- example_model_config.json: fixed/default model parameters
- example_tune_config.json: search space + Ray resource settings

Shared helper modules:
- [utils/darts_data.py](utils/darts_data.py): common Darts loader for DLinear/TiDE.
- [utils/data_shm](utils/data_shm): SHM/Ray object-store helpers for GluonTS datasets.
- [result_summary.py](result_summary.py): detailed result and summary formatting helpers.

GluonTS model files keep their own regular and SHM train loops inside each model file. This makes DLinear, TiDE, and PatchTST easier to edit independently.

## 5. How to add or edit tune config

Tune parsing logic is implemented in [class_experiment.py](class_experiment.py).

Supported tune types:
- choice
- uniform
- loguniform
- randint
- grid_search

### Example tune config

~~~json
{
  "lr": {
    "type": "loguniform",
    "min": 1e-5,
    "max": 1e-2
  },
  "batch_size": {
    "type": "choice",
    "values": [64, 128, 256]
  },
  "dropout": {
    "type": "uniform",
    "min": 0.0,
    "max": 0.3
  },
  "num_layers": {
    "type": "randint",
    "min": 2,
    "max": 6
  },
  "num_samples": 8,
  "cpus_per_trial": 4,
  "gpus_per_trial": 1
}
~~~

Reserved keys (not treated as search params):
- num_samples
- cpus_per_trial
- gpus_per_trial
- max_concurrent_trials
- ordered_search

Any parameter not present in tune config falls back to model config.

### Ordered search config

If you run with --use_ordered_search, add an ordered_search block to the tune config:

~~~json
{
  "ordered_search": {
    "key_path": "batch_size",
    "ascending": true
  }
}
~~~

The key_path must point to a tunable parameter in the generated search space.

For multiple ordering keys, use key_paths and one ascending value per key:

~~~json
{
  "ordered_search": {
    "key_paths": ["freq", "batch_size"],
    "ascending": [false, true]
  }
}
~~~

This sorts by freq descending first, then by batch_size ascending inside the same freq group. See [../ordered-scheduler/README.md](../ordered-scheduler/README.md) for the standalone scheduler docs.

## 6. How to configure each model correctly

For a given model key M:

1. Set fixed defaults in:
   - configs/M_experiment/example_model_config.json
2. Set search space and Ray resources in:
   - configs/M_experiment/example_tune_config.json
3. Ensure the experiment code reads values with the pattern:
   - config.get("param", model_config.get("param", default))

This keeps behavior consistent between fixed and tuned runs.

## 7. How to add a new model end-to-end

1. Add experiment file:
   - models/<new_model>_experiment/<new_model>_experiment.py
2. Add config directory:
   - configs/<new_model>_experiment/example_model_config.json
   - configs/<new_model>_experiment/example_tune_config.json
3. Register in [experiment_registry.py](experiment_registry.py):
   - add key to MODEL_REGISTRY
   - set file path, class name, and config directory
4. Use in [start.sh](start.sh):
   - model="<new_model>"


## 8. Dataset generation reference

The current dataset generator is [generate_dataset.py](generate_dataset.py).
It creates synthetic traffic-style CSV files from scratch and does not require an input traffic file.

## 9. How to use generate_dataset.py

Use [generate_dataset.py](generate_dataset.py) when you want to generate a synthetic traffic-style dataset from scratch without requiring [dataset/traffic/traffic.csv](dataset/traffic/traffic.csv).

This script is useful when:
- You want to generate by target file size (GB).
- You want to fix columns and infer rows, or fix rows and infer columns.
- You still want a traffic-like schema compatible with existing model configs using `date_column = "date"`.

### Output schema

The generated CSV columns follow a traffic-like pattern:
- First column: `date`
- Data columns: `0, 1, 2, ..., OT`

Notes:
- `--columns` (alias: `--series`, `--num-series`) means total number of data columns after `date`.
- The final data column is always `OT`.
- Example: `--columns 50` gives columns `date, 0, 1, ..., 48, OT`.

### CLI arguments

| Argument | Meaning | Required | Default |
|---|---|---|---|
| --gbyte or --size_gb | Target file size in GB | Yes | None |
| --rows | Optional fixed rows (columns inferred from size) | No | None |
| --columns or --series or --num-series | Optional fixed data columns (rows inferred from size) | No | None |
| --output_dir or --output or -o | Required output CSV path or output directory | Yes | None |
| --freq or -f | Timestamp frequency | No | min (choices: s, sec, second, min, h, d) |
| --seed | Random seed | No | 42 |
| --noise-scale | Noise level for generated values | No | 0.03 |
| --chunk-rows | Rows per chunk for streaming write | No | 10000 |

### Generation rules

- If you set only `--gbyte`: script uses a fixed default of 50 columns and infers rows.
- If you set `--gbyte` + `--columns`: script infers rows.
- If you set `--gbyte` + `--rows`: script infers columns.
- If you set all three (`--gbyte`, `--rows`, `--columns`): script raises an error.

### Basic usage

If your current directory is [model_experiment](.), run:

~~~bash
python generate_dataset.py \
  --gbyte 0.1 \
  --freq h \
  --output_dir dataset/traffic/synthetic_traffic_size.csv
~~~

Fix columns and infer rows to match size:

~~~bash
python generate_dataset.py \
  --gbyte 1 \
  --columns 50 \
  --freq min \
  --output_dir /project/lt200238-tsfm/Daveza/dataset/synthetic_traffic_1gb.csv
~~~

Fix rows and infer columns to match size:

~~~bash
python generate_dataset.py \
  --gbyte 1 \
  --rows 300000 \
  --freq min \
  --output_dir dataset/traffic/synthetic_traffic_from_rows.csv
~~~

Invalid usage example (will error):

~~~bash
python generate_dataset.py --gbyte 1 --rows 300000 --columns 50
~~~

### Path tip (avoid nested folders)

If your current working directory is [model_experiment](.), do not prefix output with `model_experiment/` again.

Use:
- `dataset/traffic/synthetic_traffic.csv`

Instead of:
- `model_experiment/dataset/traffic/synthetic_traffic.csv`

## 10. Public Dataset Links and Quick Test Runner

Use [run_experiment.sh](run_experiment.sh) as the quick local entry script for checks on public datasets. The old run_experiment_test.sh wrapper is no longer part of the current layout.

### Public dataset links (LSF)

- Source folder: [Hugging Face LSF](https://huggingface.co/datasets/dunzane/time-series-dataset/tree/main/LSF)
- traffic.csv: [download](https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/main/LSF/traffic/traffic.csv?download=true)
- electricity.csv: [download](https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/main/LSF/electricity/electricity.csv?download=true)
- weather.csv: [download](https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/main/LSF/weather/weather.csv?download=true)

### Suggested local paths

Store downloaded files here:

- `dataset/traffic/traffic.csv`
- `dataset/electricity/electricity.csv`
- `dataset/weather/weather.csv`

### How to use run_experiment.sh

Open [run_experiment.sh](run_experiment.sh) and set these variables:

- `model` (example: `patchtst`, `dlinear`, `tide`, `patchtst_gluonts`)
- `data_path` (example: `dataset/traffic/traffic.csv`)
- `max_concurrent` (example: `1`)
- `num_trials` (example: `4`)

Then run:

~~~bash
python run_experiment.sh
~~~

### Example settings in run_experiment.sh

~~~bash
model="patchtst"
data_path="dataset/traffic/traffic.csv"
max_concurrent=1
num_trials=4
~~~

### What this script runs

The script calls [run_experiment.py](run_experiment.py) with:

- selected `--model`
- selected `--data`
- `configs/<model>_experiment/example_model_config.json`
- `configs/<model>_experiment/example_tune_config.json`
- selected `--num_trials`
- optional flags already present in the script (`--log_sys_usage`, `--time`)

### Test one by one for the 3 datasets

1. Set `data_path="dataset/traffic/traffic.csv"`, run `python run_experiment.sh`
2. Set `data_path="dataset/electricity/electricity.csv"`, run again
3. Set `data_path="dataset/weather/weather.csv"`, run again
