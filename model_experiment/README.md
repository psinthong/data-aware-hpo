# Model Experiment Reference

This document explains how to use the `model_experiment` framework: generate
datasets, run model experiments, choose optional runtime modes, and edit model
and tune configs.

Assume commands in this file are run from this directory:

```bash
cd model_experiment
```

The environment setup is documented in the repository-level
[README.md](../README.md).

TimesFM 2.5 is the exception: run it from a dedicated `ray_timesfm`
environment installed with [../requirements-timesfm.txt](../requirements-timesfm.txt).
It needs `transformers==5.9.0`, while `chronos-forecasting` and
`granite-tsfm` currently require `transformers<5`.
This environment includes `gluonts` only because TimesFM reuses the shared
`utils/data_shm` preprocessing helpers.

## 1. Generate Datasets

Use [generate_dataset.py](generate_dataset.py) to create synthetic
traffic-style CSV files. The script writes data in chunks, so it can create
larger files without holding the full CSV in memory.

### Output Schema

The generated CSV has this shape:

- First column: `date`
- Data columns: `0`, `1`, `2`, ..., `OT`
- The final data column is always `OT`

For example, `--columns 5` creates:

```text
date,0,1,2,3,OT
```

### Dataset CLI

```bash
python generate_dataset.py \
  --gbyte 0.01 \
  --columns 50 \
  --freq min \
  --output dataset/synthetic_0p01gb.csv
```

| Argument | Meaning |
|---|---|
| `--gbyte`, `--size_gb` | Target file size in GB. Required. |
| `--rows` | Fix the row count and infer the number of data columns from `--gbyte`. |
| `--columns`, `--series`, `--num-series` | Fix the number of data columns and infer rows from `--gbyte`. |
| `--output_dir`, `--output`, `-o` | Output CSV path or output directory. Required. |
| `--freq`, `-f` | Timestamp frequency. Choices: `s`, `sec`, `second`, `min`, `h`, `d`. Default: `min`. |
| `--seed` | Random seed. Default: `42`. |
| `--noise-scale` | Noise level in normalized value space. Default: `0.03`. |
| `--chunk-rows` | Rows per write chunk. Default: `10000`. |

### Generation Modes

Use only target size. The script uses 50 data columns and infers rows:

```bash
python generate_dataset.py \
  --gbyte 0.01 \
  --freq min \
  --output dataset/synthetic_size_only.csv
```

Fix columns and infer rows:

```bash
python generate_dataset.py \
  --gbyte 1 \
  --columns 862 \
  --freq min \
  --output dataset/synthetic_1gb.csv
```

Fix rows and infer columns:

```bash
python generate_dataset.py \
  --gbyte 1 \
  --rows 300000 \
  --freq min \
  --output dataset/synthetic_from_rows.csv
```

Generate second-level timestamps:

```bash
python generate_dataset.py \
  --gbyte 0.01 \
  --columns 20 \
  --freq s \
  --output dataset/synthetic_seconds.csv
```

Do not set `--rows` and `--columns` together. The script needs one side free
so it can infer the other side from `--gbyte`.

If `--output` points to a directory instead of a `.csv` file, the script creates
a generated filename inside that directory.

Check generated files (size, columns, rows derived from size; `EXACT=1` also counts lines):

```bash
./verify_datasets.sh dataset/*.csv
```

## 2. Run Model Experiments

Use [run_experiment.py](run_experiment.py) to run one model through Ray Tune.
The script loads the model class from [experiment_registry.py](experiment_registry.py),
loads JSON configs, creates a Ray Tune search space, and writes result CSV files.

### Model CLI

```bash
python run_experiment.py \
  --model dlinear_gluonts \
  --data dataset/synthetic_0p01gb.csv \
  --model_config configs/dlinear_gluonts_experiment/example_model_config.json \
  --tune_config configs/dlinear_gluonts_experiment/example_tune_config.json \
  --max_concurrent 1 \
  --num_trials 1 \
  --output_file results/dlinear_gluonts/quickstart.csv \
  --time \
  --log_sys_usage
```

| Argument | Meaning |
|---|---|
| `--model` | Model key registered in [experiment_registry.py](experiment_registry.py). Required. |
| `--data` | Path to the input CSV. Required. Relative paths are resolved from the current working directory. |
| `--model_config` | JSON file for fixed/default model parameters. If omitted, uses `configs/<model>_experiment/example_model_config.json`. |
| `--tune_config` | JSON file for tune/search-space parameters and Ray resources. If omitted, uses `configs/<model>_experiment/example_tune_config.json`. |
| `--output_file` | Detailed result CSV path. Parent directories are created when needed. |
| `--max_concurrent` | Maximum Ray Tune trials allowed to run at the same time. If omitted, defaults to `1`. |
| `--num_trials` | Total Ray Tune trials to run. If omitted, defaults to `1`. |
| `--time` | Adds launcher-level timing and summary runtime fields. |
| `--log_sys_usage` | Enables CPU/GPU/RAM/VRAM monitoring through [utils/patch_util_monitor.py](utils/patch_util_monitor.py). |
| `--use_shm` | Uses SHM/Ray object-store dataset helpers from [utils/data_shm](utils/data_shm). |
| `--use_ordered_search` | Uses `OrderByParamSearch` from [../ordered-scheduler/search_alg_order.py](../ordered-scheduler/search_alg_order.py). |
| `--seed` | Seeds both which trial configs get drawn and each trial's training RNG (`config["train_seed"]`, read by every model). Two runs sharing a seed draw the same configs and, for a shared config, train from the same weight init/dropout/shuffle draws -- e.g. lets a baseline run and a `--use_shm` run be compared directly. Omit for unseeded behavior. |

### run_experiment.sh Variables

For repeated local runs, edit [run_experiment.sh](run_experiment.sh). The top of
the file contains the variables intended for users to change:

```bash
model="dlinear_gluonts"
data_path="dataset/synthetic_0p01gb.csv"
max_concurrent=1
num_trials=1

USE_SHM=0
USE_ORDERED_SEARCH=0
LOG_SYS_USAGE=1
MEASURE_TIME=1
```

Then run:

```bash
bash run_experiment.sh
```

### SHM Mode

`--use_shm` is useful when many trials would otherwise read and preprocess the
same dataset repeatedly. The SHM implementation lives in [utils/data_shm](utils/data_shm).

Supported models:

- `dlinear_gluonts`
- `tide_gluonts`
- `patchtst_gluonts`
- `timesfm`
- `chronos2`

Unsupported models:

- `dlinear`
- `tide`
- `patchtst`

If `--use_shm` is used with an unsupported model, the framework exits with a
clear error instead of silently falling back to normal loading.

To make an unsupported model support SHM mode, implement
`create_train_function_shm` on the experiment class.

Two environment variables control the shared dataset cache (both unset by default):

| Variable | Effect |
|---|---|
| `DATA_CACHE_MAX_ENTRIES=<n>` | bounds the cache to `n` datasets with LRU eviction, so dispatch order decides how often a dataset is re-parsed (ordering study) |
| `DATA_CACHE_SHARD_BY_KEY=1` | one cache actor per dataset key instead of one shared actor, so concurrent trials don't queue behind a single actor (main study) |

Self-check for the SHM transforms and cache actor (CPU only, a few seconds):

```bash
python -m utils.data_shm.check_shared_time_features
```

### Ordered Search

`--use_ordered_search` tells Ray Tune to generate all sampled configs first,
then sort them with `ordered_search` from the tune config.

Source and standalone usage reference:

- [../ordered-scheduler/search_alg_order.py](../ordered-scheduler/search_alg_order.py)
- [../ordered-scheduler/README.md](../ordered-scheduler/README.md)

Single-key ordering:

```json
{
  "ordered_search": {
    "key_path": "freq",
    "ascending": false
  }
}
```

Multi-key ordering:

```json
{
  "ordered_search": {
    "key_path": ["freq", "batch_size"],
    "ascending": [false, true]
  }
}
```

This sorts by `freq` descending first. If two configs have the same `freq`, it
then sorts by `batch_size` ascending.

Important: ordering controls trial submission order. The current
`model_experiment` runner submits up to `--max_concurrent` trials at a time.

## 3. Available Models

The registry is defined in [experiment_registry.py](experiment_registry.py).

| Model key | Experiment file | Config directory | SHM |
|---|---|---|---|
| `dlinear` | [models/dlinear_experiment.py](models/dlinear_experiment.py) | [configs/dlinear_experiment](configs/dlinear_experiment) | No |
| `tide` | [models/tide_experiment.py](models/tide_experiment.py) | [configs/tide_experiment](configs/tide_experiment) | No |
| `patchtst` | [models/patchtst_experiment.py](models/patchtst_experiment.py) | [configs/patchtst_experiment](configs/patchtst_experiment) | No |
| `dlinear_gluonts` | [models/dlinear_gluonts_experiment.py](models/dlinear_gluonts_experiment.py) | [configs/dlinear_gluonts_experiment](configs/dlinear_gluonts_experiment) | Yes |
| `tide_gluonts` | [models/tide_gluonts_experiment.py](models/tide_gluonts_experiment.py) | [configs/tide_gluonts_experiment](configs/tide_gluonts_experiment) | Yes |
| `patchtst_gluonts` | [models/patchtst_gluonts_experiment.py](models/patchtst_gluonts_experiment.py) | [configs/patchtst_gluonts_experiment](configs/patchtst_gluonts_experiment) | Yes |
| `timesfm` | [models/timesfm_experiment.py](models/timesfm_experiment.py) | [configs/timesfm_experiment](configs/timesfm_experiment) | Yes |
| `chronos2` | [models/chronos2_experiment.py](models/chronos2_experiment.py) | [configs/chronos2_experiment](configs/chronos2_experiment) | Yes |

`timesfm` should be run from `ray_timesfm`. Installing
`chronos-forecasting` or `granite-tsfm` into that environment can downgrade
`transformers` below 5.x and remove `TimesFm2_5ModelForPrediction`.

Common helpers:

- [class_experiment.py](class_experiment.py): base experiment flow, config loading, Ray Tune setup, normal/SHM train function selection.
- [utils/darts_data.py](utils/darts_data.py): shared Darts data loader.
- [utils/data_shm](utils/data_shm): SHM datasets, cache actor, and cache-key helpers.
- [result_summary.py](result_summary.py): detailed result and summary formatting.

## 4. Config Files

Each model uses two JSON files:

- `example_model_config.json`: fixed/default model parameters.
- `example_tune_config.json`: search space, Ray resources, and optional ordered search settings.

Values from tune config override model config for each sampled trial. Parameters
not present in tune config fall back to model config.

### Model Config

Use model config for values that should exist in every trial:

```json
{
  "context_length": 512,
  "prediction_length": 96,
  "max_epochs": 1
}
```

Some model configs contain model-specific data sampling keys. For example,
`num_samples` in TimesFM or Chronos-2 model config is a model data/window
sampling setting. It is not Ray Tune trial count.

### Tune Config

Supported search-space types are parsed by [class_experiment.py](class_experiment.py):

- `choice`
- `uniform`
- `loguniform`
- `randint`
- `grid_search`

Example:

```json
{
  "lr": {
    "type": "loguniform",
    "min": 1e-5,
    "max": 1e-2
  },
  "batch_size": {
    "type": "choice",
    "values": [128, 256]
  },
  "freq": {
    "type": "choice",
    "values": ["min", "h"]
  },
  "ordered_search": {
    "key_path": ["freq", "batch_size"],
    "ascending": [false, true]
  },
  "cpus_per_trial": 0,
  "gpus_per_trial": 1
}
```

Reserved tune config keys:

- `cpus_per_trial`
- `gpus_per_trial`
- `ordered_search`

Tune config should stay focused on search-space values, per-trial Ray
resources, and optional `ordered_search`. Set Ray Tune trial count with
`run_experiment.py --num_trials`, and set trial concurrency with
`run_experiment.py --max_concurrent`.

## 5. Output Files

`--output_file` writes the detailed per-trial CSV. The summary output is written
next to it by [result_summary.py](result_summary.py).

Runtime fields depend on the flags used:

- `--time`: adds total experiment runtime fields.
- `--log_sys_usage`: keeps performance metrics such as CPU, RAM, GPU, and VRAM usage.
- `--time --log_sys_usage`: keeps both runtime and system usage summaries.

Every model also reports a `final_loss` column (training loss, not a
forecast-accuracy metric) when training succeeds: GluonTS models report the
best epoch-level `train_loss` from PyTorch Lightning's checkpoint callback,
Chronos-2 the last logged HuggingFace `Trainer` step loss, TimesFM the last
training-batch loss. Not comparable across models -- only within one
model's own runs, e.g. to check a baseline and `--use_shm` run (same
`--seed`) pick the same best trial.

## 6. Adding a Model

To add a new model:

1. Add `models/<new_model>_experiment.py`.
2. Add `configs/<new_model>_experiment/example_model_config.json`.
3. Add `configs/<new_model>_experiment/example_tune_config.json`.
4. Register the model in [experiment_registry.py](experiment_registry.py).
5. Run it with `python run_experiment.py --model <new_model> ...`.

You can also register an exact model path directly instead of following the
default `models/<name>_experiment.py` naming style. Paths in the registry are
relative to the `model_experiment` directory:

```python
MODEL_REGISTRY = {
    "my_model": ExperimentSpec(
        "models/custom_folder/my_model_file.py",
        "MyModelExperiment",
        "configs/my_model_experiment",
    ),
}
```

This is useful when a model file must stay in a custom folder or when the model
key and filename do not match the standard project convention.
