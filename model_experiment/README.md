# Model Experiment Guide (Start.sh Focus)

This repository runs Ray Tune experiments for multiple time-series models.
This guide focuses on how to configure and use [start.sh](start.sh).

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
  - itransformer_gluonts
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
  --log_sys_usage
~~~

Important notes:
- Your config directory must follow this naming rule: configs/<model>_experiment/.
- max_concurrent from CLI overrides max_concurrent_trials in tune config.

## 3. CLI Argument Meanings (--...)

Use double hyphen for long options, for example --data (not -data).

| Argument | Meaning | Required | Default behavior |
|---|---|---|---|
| --model | Model key to run. Must exist in the parser choices/model map. | Yes | No default. You must provide one of: tide, tide_gluonts, itransformer_gluonts, dlinear, dlinear_gluonts, patchtst, patchtst_gluonts, timesfm, chronos2 |
| --data | Path to input dataset file (CSV/NPZ depending on model implementation). Relative paths are resolved from repository root. | Yes | No default. Must point to an existing file. |
| --model_config | Path to fixed model parameters JSON. | No | If omitted, uses configs/<model>_experiment/example_model_config.json |
| --tune_config | Path to tune/search-space JSON. | No | If omitted, uses configs/<model>_experiment/example_tune_config.json |
| --max_concurrent | Max number of concurrent Ray Tune trials. | No | If omitted, uses max_concurrent_trials from tune config (fallback 1) |
| --log_sys_usage | Enable system usage metrics collection (perf/* columns) and include perf summary aggregation. | No | False if not provided |
| --time | Measure total end-to-end experiment runtime in launcher and write total time fields to summary output. | No | False if not provided |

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

The active model registry is in [run_experiment.py](run_experiment.py).

| Model key (--model) | Experiment file | Config directory |
|---|---|---|
| tide | [models/tide_experiment/tide_experiment.py](models/tide_experiment/tide_experiment.py) | [configs/tide_experiment](configs/tide_experiment) |
| tide_gluonts | [models/tide_gluonts_experiment/tide_gluonts_experiment.py](models/tide_gluonts_experiment/tide_gluonts_experiment.py) | [configs/tide_gluonts_experiment](configs/tide_gluonts_experiment) |
| itransformer_gluonts | [models/itransformer_gluonts_experiment/itransformer_gluonts_experiment.py](models/itransformer_gluonts_experiment/itransformer_gluonts_experiment.py) | [configs/itransformer_gluonts_experiment](configs/itransformer_gluonts_experiment) |
| dlinear | [models/dlinear_experiment/dlinear_experiment.py](models/dlinear_experiment/dlinear_experiment.py) | [configs/dlinear_experiment](configs/dlinear_experiment) |
| dlinear_gluonts | [models/dlinear_gluonts_experiment/dlinear_gluonts_experiment.py](models/dlinear_gluonts_experiment/dlinear_gluonts_experiment.py) | [configs/dlinear_gluonts_experiment](configs/dlinear_gluonts_experiment) |
| patchtst | [models/patchtst_experiment/patchtst_experiment.py](models/patchtst_experiment/patchtst_experiment.py) | [configs/patchtst_experiment](configs/patchtst_experiment) |
| patchtst_gluonts | [models/patchtst_gluonts_experiment/patchtst_gluonts_experiment.py](models/patchtst_gluonts_experiment/patchtst_gluonts_experiment.py) | [configs/patchtst_gluonts_experiment](configs/patchtst_gluonts_experiment) |
| timesfm | [models/timesfm_experiment/timesfm_experiment.py](models/timesfm_experiment/timesfm_experiment.py) | [configs/timesfm_experiment](configs/timesfm_experiment) |
| chronos2 | [models/chronos2_experiment/chronos2_experiment.py](models/chronos2_experiment/chronos2_experiment.py) | [configs/chronos2_experiment](configs/chronos2_experiment) |

Each config directory should contain:
- example_model_config.json: fixed/default model parameters
- example_tune_config.json: search space + Ray resource settings

## 5. How to add or edit tune config

Tune parsing logic is implemented in [class_experiment.py](class_experiment.py).

Supported tune types:
- choice
- uniform
- loguniform
- randint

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

Any parameter not present in tune config falls back to model config.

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
3. Register in [run_experiment.py](run_experiment.py):
   - add key to parser choices
   - add key to model_map (file path, class name, config dir)
4. Use in [start.sh](start.sh):
   - model="<new_model>"

Optional if you use generated SLURM scripts:
- Update [temp/generate_scripts.py](temp/generate_scripts.py) MODELS dictionary,
  then regenerate scripts.

## 8. How to use generate_traffic.py

Use [generate_traffic.py](generate_traffic.py) to create synthetic traffic files by repeating the first 10,000 rows from [dataset/traffic/traffic.csv](dataset/traffic/traffic.csv) with continuous timestamps.

### CLI arguments

| Argument | Meaning | Required | Default |
|---|---|---|---|
| --input or -i | Source traffic file | No | dataset/traffic/traffic.csv |
| --repeats or -r | Number of 10,000-row blocks to repeat | Yes | None |
| --output or -o | Output synthetic CSV path | No | dataset/traffic/synthetic_traffic_copy.csv |
| --freq or -f | Timestamp frequency | No | h (choices: min, h, d) |

### Basic usage

Generate a small local test file:

~~~bash
python generate_traffic.py \
  --repeats 20 \
  --output dataset/traffic/synthetic_traffic_local.csv \
  --freq h
~~~

Generate a file for cluster naming convention (used by start.sh pattern):

~~~bash
python generate_traffic.py \
  --input dataset/traffic/traffic.csv \
  --repeats 200 \
  --output /project/lt200238-tsfm/Daveza/dataset/synthetic_traffic_1gb.csv \
  --freq min
~~~

### Important behavior notes

- The script always uses only the first 10,000 rows of input as the base block.
- If --output is provided, it writes in streaming mode (append per repeat) to reduce memory usage.
- If --output is omitted, it keeps all repeated blocks in memory and returns one combined DataFrame.
- For very large outputs, prefer --freq min as suggested by the script help text.

### How to map this to start.sh dataSize

- [start.sh](start.sh#L87) expects files named synthetic_traffic_${dataSize}gb.csv on your cluster path.
- dataSize in [start.sh](start.sh#L71) is only a selector in filename/path. You must create matching files yourself.
- Practical workflow:
  - Generate candidate file with --repeats.
  - Check real file size.
  - Adjust --repeats until size is close to target (1, 5, 10, 20 GB).

Check file size quickly:

~~~bash
ls -lh /project/lt200238-tsfm/Daveza/dataset/synthetic_traffic_1gb.csv
~~~

## 9. Data size and concurrency in generated scripts

The generated script matrix is defined in [temp/generate_scripts.py](temp/generate_scripts.py):
- DATA_SIZES = [1, 5, 10, 20]
- CONCURRENCIES = [1, 2, 4]
- CUDA_MAP = {1: "0", 2: "0,1", 4: "0,1,2,3"}

This controls files under:
- [run_model_gpu](run_model_gpu)
- [run_model_gpu-limit](run_model_gpu-limit)

## 10. Practical checklist before running

- Confirm selected model has matching config directory:
  - configs/<model>_experiment/
- Confirm dataset path exists for selected dataSize.
- Confirm max_concurrent is valid for available GPU/CPU resources.
- If using SLURM scripts generated by helper, regenerate after changing matrix settings.
