# Data-Aware HPO

This guide is the starting point for running time-series HPO experiments in this repository. It walks through environment setup, dataset generation, model selection, config editing, local/Ray Tune execution, ordered scheduling, and slurm usage.

Repository layout:

- [`model_experiment/`](model_experiment): the main framework for model experiments
- [`ordered-scheduler/`](ordered-scheduler): a custom Ray Tune search algorithm for deterministic trial ordering
- [`slurm/`](slurm): standalone Ray Tune + slurm example scripts

## 1. Environment Setup

Create a conda environment named `ray_stable`, then install dependencies from [`requirements.txt`](requirements.txt):

```bash
conda create -n ray_stable python=3.10.19 -y
conda activate ray_stable
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Quickly verify that the experiment CLI is available:

```bash
python model_experiment/run_experiment.py --help
```

If the command prints help text and the available model list, the environment is ready at a basic level.

## 2. Generate a Dataset

The main dataset script is [`model_experiment/generate_dataset.py`](model_experiment/generate_dataset.py). It creates a synthetic traffic-style CSV by target file size.

Generated schema:

- first column: `date`
- data columns: `0, 1, 2, ..., OT`
- final data column: `OT`

Enter the experiment directory:

```bash
cd model_experiment
```

### Small Local Dataset

```bash
python generate_dataset.py \
  --gbyte 0.01 \
  --columns 50 \
  --freq min \
  --output dataset/synthetic_traffic_0p01gb.csv
```

What this command means:

- `--gbyte 0.01`: target file size is about 0.01 GB
- `--columns 50`: generate 50 data columns after `date`
- `--freq min`: timestamps are spaced by 1 minute
- `--output ...csv`: output CSV path

### Second-Level Dataset

```bash
python generate_dataset.py \
  --gbyte 0.01 \
  --columns 20 \
  --freq s \
  --output dataset/synthetic_seconds.csv
```

Supported `--freq` values:

- `s`, `sec`, `second`: second-level timestamps
- `min`: minute-level timestamps
- `h`: hourly timestamps
- `d`: daily timestamps

### Control the Dataset Shape

Fix the number of columns and let the script infer rows from the target size:

```bash
python generate_dataset.py \
  --gbyte 1 \
  --columns 862 \
  --freq min \
  --output dataset/synthetic_traffic_1gb.csv
```

Fix the number of rows and let the script infer columns from the target size:

```bash
python generate_dataset.py \
  --gbyte 1 \
  --rows 300000 \
  --freq min \
  --output dataset/synthetic_from_rows.csv
```

Do not set `--rows` and `--columns` at the same time, because the script needs to infer one side from `--gbyte`.

Other useful options:

- `--seed`: random seed
- `--noise-scale`: generated value noise level
- `--chunk-rows`: rows written per chunk, useful for reducing RAM usage when generating large files

## 3. Choose a Model

Model keys for `--model`:

| Model | Backend | Config directory | Use case |
|---|---|---|---|
| `dlinear` | Darts | [`configs/dlinear_experiment`](model_experiment/configs/dlinear_experiment) | Darts DLinear baseline |
| `tide` | Darts | [`configs/tide_experiment`](model_experiment/configs/tide_experiment) | Darts TiDE baseline |
| `patchtst` | Transformers/TSFM | [`configs/patchtst_experiment`](model_experiment/configs/patchtst_experiment) | TSFM PatchTST implementation |
| `dlinear_gluonts` | GluonTS | [`configs/dlinear_gluonts_experiment`](model_experiment/configs/dlinear_gluonts_experiment) | GluonTS DLinear |
| `tide_gluonts` | GluonTS | [`configs/tide_gluonts_experiment`](model_experiment/configs/tide_gluonts_experiment) | GluonTS TiDE |
| `patchtst_gluonts` | GluonTS | [`configs/patchtst_gluonts_experiment`](model_experiment/configs/patchtst_gluonts_experiment) | GluonTS PatchTST |
| `timesfm` | TimesFM/Transformers | [`configs/timesfm_experiment`](model_experiment/configs/timesfm_experiment) | TimesFM LoRA fine-tuning |
| `chronos2` | chronos-forecasting | [`configs/chronos2_experiment`](model_experiment/configs/chronos2_experiment) | Chronos-2 fine-tuning |

Each model has two config files:

- `example_model_config.json`: fixed/default model parameters
- `example_tune_config.json`: search space, per-trial resources, and ordered search settings

## 4. Run with run_experiment.sh

The easiest way to run an experiment is to edit [`model_experiment/run_experiment.sh`](model_experiment/run_experiment.sh).

Open the file and change these variables:

```python
model = "tide"
data_path = "dataset/weather/weather.csv"
max_concurrent = 2
num_trials = 4
```

Example using a generated dataset:

```python
model = "patchtst_gluonts"
data_path = "dataset/synthetic_traffic_0p01gb.csv"
max_concurrent = 1
num_trials = 4
```

Then run:

```bash
cd model_experiment
python run_experiment.sh
```

The wrapper calls [`run_experiment.py`](model_experiment/run_experiment.py) with configs selected from the model name:

```text
configs/<model>_experiment/example_model_config.json
configs/<model>_experiment/example_tune_config.json
```

The current wrapper includes `--use_shm` and `--use_ordered_search` in the command list. Remove those two flags from `cmd` if you want the simplest regular run. If a model does not implement SHM mode, the framework falls back to normal CSV loading.

Results are written to:

```text
model_experiment/results/<model>/max_concurrent_<N>/
```

The output includes both a detailed result CSV and a summary CSV.

## 5. Run Directly with the CLI

You can also call the CLI directly:

```bash
cd model_experiment
python run_experiment.py \
  --model patchtst_gluonts \
  --data dataset/synthetic_traffic_0p01gb.csv \
  --model_config configs/patchtst_gluonts_experiment/example_model_config.json \
  --tune_config configs/patchtst_gluonts_experiment/example_tune_config.json \
  --max_concurrent 1 \
  --num_trials 4 \
  --output_file results/patchtst_gluonts/smoke.csv \
  --log_sys_usage \
  --time
```

Common flags:

| Flag | Purpose |
|---|---|
| `--model` | Model key, such as `dlinear`, `patchtst_gluonts`, or `timesfm` |
| `--data` | Path to the input CSV |
| `--model_config` | Path to the fixed/default model config |
| `--tune_config` | Path to the search-space and resource config |
| `--max_concurrent` | Number of concurrent trials; overrides the tune config |
| `--num_trials` | Total number of trials; overrides `num_samples` |
| `--output_file` | Path for the detailed result CSV |
| `--log_sys_usage` | Record CPU/GPU/RAM/VRAM metrics |
| `--time` | Record runtime metrics and summary timing |
| `--use_shm` | Use Ray object-store caching to reduce repeated dataset preprocessing |
| `--use_ordered_search` | Use ordered search from the tune config |

## 6. Edit Configs

Think of the two config files this way:

- `example_model_config.json`: default values the model needs even when not tuning
- `example_tune_config.json`: parameters to sweep/tune and resources per trial

Example tune config:

```json
{
  "lr": {
    "type": "choice",
    "values": [1e-6, 1e-5, 1e-4]
  },
  "batch_size": {
    "type": "choice",
    "values": [128, 256]
  },
  "ordered_search": {
    "key_path": "freq",
    "ascending": false
  },
  "cpus_per_trial": 0,
  "gpus_per_trial": 1,
  "num_samples": 4
}
```

Supported search-space types:

- `choice`
- `uniform`
- `loguniform`
- `randint`
- `grid_search`

Important resource keys:

- `cpus_per_trial`: Ray logical CPU resources reserved per trial
- `gpus_per_trial`: Ray logical GPU resources reserved per trial
- `max_concurrent_trials`: concurrent trial limit when the CLI does not override it
- `num_samples`: total trial count when the CLI does not override it

The current main pattern is:

```json
"ordered_search": {
  "key_path": "freq",
  "ascending": false
},
"cpus_per_trial": 0,
"gpus_per_trial": 1
```

## 7. Use SHM

Add `--use_shm` when you want to reduce repeated CSV loading and preprocessing across multiple trials:

```bash
python run_experiment.py \
  --model patchtst_gluonts \
  --data dataset/synthetic_traffic_0p01gb.csv \
  --max_concurrent 2 \
  --num_trials 4 \
  --use_shm \
  --time
```

This is useful when the dataset is large and multiple trials load the same data repeatedly. SHM adapters live in [`model_experiment/utils/data_shm`](model_experiment/utils/data_shm), especially for GluonTS, TimesFM, and Chronos-2 paths.

## 8. Use ordered-scheduler

The ordered scheduler controls the order of trials before Ray Tune runs them. For example, you can run `freq="h"` before `freq="min"`, or sort by multiple keys.

Enable it with:

```bash
--use_ordered_search
```

Then configure it in the tune config:

```json
{
  "ordered_search": {
    "key_path": "freq",
    "ascending": false
  }
}
```

Multiple keys:

```json
{
  "ordered_search": {
    "key_paths": ["freq", "batch_size"],
    "ascending": [false, true]
  }
}
```

This means:

1. Sort by `freq` descending first.
2. If `freq` is the same, sort by `batch_size` ascending.

Read more in [`ordered-scheduler/README.md`](ordered-scheduler/README.md).

## 9. Run on slurm

There are two slurm paths.

### Run model_experiment on a Cluster

Use [`model_experiment/start.sh`](model_experiment/start.sh).

Edit the main variables:

```bash
model="patchtst_gluonts"
dataSize=1
max_concurrent=1
```

Then submit:

```bash
cd model_experiment
sbatch start.sh
```

`start.sh` calls:

```bash
python run_experiment.py \
  --model $model \
  --data /project/lt200238-tsfm/Daveza/dataset/synthetic_traffic_${dataSize}gb.csv \
  --model_config configs/${model}_experiment/example_model_config.json \
  --tune_config configs/${model}_experiment/example_tune_config.json \
  --max_concurrent $max_concurrent \
  --time \
  --log_sys_usage
```

### Run the Standalone Ray Tune + slurm Example

Use the [`slurm/`](slurm) directory:

```bash
sbatch slurm/head.sh
```

Read more in [`slurm/README.md`](slurm/README.md).

## 10. Additional Documentation

- [`model_experiment/README.md`](model_experiment/README.md): framework, CLI, config, SHM, and new-model reference
- [`ordered-scheduler/README.md`](ordered-scheduler/README.md): single-key and multi-key ordered search
- [`slurm/README.md`](slurm/README.md): Ray Tune with slurm scripts
