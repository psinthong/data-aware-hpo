# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Data-aware HPO is a Ray Tune hyperparameter optimization framework for distributed time-series forecasting experiments on Slurm-managed HPC clusters. It supports multiple forecasting models (Darts and GluonTS backends, plus foundation models) via a pluggable architecture, and includes a SHM-backed dataset path that lets concurrent Ray trials share preprocessed arrays zero-copy via Ray's Plasma object store.

## Setup

```bash
# Root-level (CIFAR-10 examples / OrderByParamSearch demos)
pip install -r requirements.txt

# Model experiment framework
conda create -n ray_stable python=3.10.19 -y
conda activate ray_stable
pip install -r model_experiment/requirements.txt
```

## Common Commands

```bash
# Run a model experiment locally
python model_experiment/run_experiment.py \
  --model tide \
  --data /path/to/data.csv \
  --model_config model_experiment/configs/tide_experiment/example_model_config.json \
  --tune_config model_experiment/configs/tide_experiment/example_tune_config.json \
  --max_concurrent 1 \
  --num_trials 4 \
  --use_shm \
  --log_sys_usage \
  --time

# Quick local smoke test (Python wrapper, despite the .sh extension)
python model_experiment/run_experiment_test.sh

# Generate synthetic data — two distinct scripts:
#   generate_traffic.py: repeats an existing CSV N times to grow it
python model_experiment/generate_traffic.py \
  --repeats 200 --output synthetic_traffic_1gb.csv --freq min

#   generate_dataset.py: synthesizes a traffic-like CSV from scratch by target size
python model_experiment/generate_dataset.py \
  --gbyte 1 --freq min --output synthetic_traffic_1gb.csv

# Submit distributed job to Slurm (model experiments)
#   Edit the model/dataSize/max_concurrent shell vars near the top of start.sh first.
sbatch model_experiment/start.sh

# Submit Ray head node job to Slurm (root-level demos)
sbatch head.sh
```

## Architecture

### Two-Tier Structure

**Root level** contains standalone examples:
- `ray_tune_pytorch.py` — CIFAR-10 training with custom search algorithm
- `search_alg_order.py` — `OrderByParamSearch` class (extends Ray's `BasicVariantGenerator`)
- `head.sh` / `launchWorkers.sh` — Slurm scripts for Ray head/worker nodes

**`model_experiment/`** contains the production HPO framework:
- `run_experiment.py` — CLI entry point; registers models in `model_map`, resolves paths, builds the output CSV (per-trial + summary)
- `class_experiment.py` — `BaseRayTuneExperiment` abstract base class (config loading, search space construction, Tuner creation, system-metrics aggregation, Ray init)
- `models/<name>_experiment/` — One subclass per model implementing `load_data`, `create_train_function`, `run_experiment`
- `configs/<name>_experiment/` — Two JSON files per model: `example_model_config.json` (fixed params) + `example_tune_config.json` (search space + Tune settings)
- `generate_dataset.py` / `generate_traffic.py` — synthetic dataset producers (size-driven vs. repeat-an-existing-CSV)
- `shm_gluonts_dataset.py`, `data_cache_actor.py`, `hashfuc.py` — SHM/zero-copy dataset stack (see "SHM dataset path" below)
- `utils/patch_util_monitor.py` — patches Ray's `UtilMonitor` to emit `perf/peak_*` and `perf/active_avg_*` alongside the regular `perf/*` averages
- `run_experiment_test.sh` — Python wrapper (`subprocess`-runs `run_experiment.py` with a fixed config for quick local checks)
- `start.sh` — Slurm submission script; model / data size / concurrency configured via shell vars at the top

### Data Flow

```
start.sh → run_experiment.py
  → ModelExperimentClass.load_model_config() + load_tune_config()
  → build_search_space()              # merges tune_config keys over model_config
  → load_data()                       # per-trial loader, OR (if --use_shm):
        DataCacheActor.get_or_load_shm(dataset_key)
          → preprocess_to_shm() (once) → ray.put → ShmGluonTSDataset
  → create_train_function()           # model-specific Ray Tune trainable
  → build_tuner()                     # tune.Tuner with FIFOScheduler
  → tuner.fit()
  → aggregate_system_metrics()        # avg / peak / active_avg perf/* per trial
  → add_runtime_summary_metrics()     # avg load/train/ray_put/ray_get times
  → CSV export (per-trial + summary_<name>.csv)
```

### Config System

Tune configs use standard Ray Tune syntax (`loguniform`, `uniform`, `choice`, `randint`) plus reserved keys: `num_samples`, `cpus_per_trial`, `gpus_per_trial`, `max_concurrent_trials`.

`build_search_space()` in [class_experiment.py:86-99](model_experiment/class_experiment.py#L86-L99) merges the tune config's search params into the model config dict — tune config keys win.

CLI overrides that take precedence over the tune config:
- `--max_concurrent` overrides `max_concurrent_trials`
- `--num_trials` overrides `num_samples`

### Search algorithm / scheduler

`model_experiment/` uses Ray Tune's default search algorithm with `FIFOScheduler` ([class_experiment.py:133](model_experiment/class_experiment.py#L133)). The custom `OrderByParamSearch` in [search_alg_order.py](search_alg_order.py) is used only by the root-level CIFAR-10 demos, not by the model experiments.

### Runtime & system metrics

- **System metrics** — [utils/patch_util_monitor.py](model_experiment/utils/patch_util_monitor.py) patches Ray's `UtilMonitor.get_data()` to emit, for each `perf/*` metric, a `perf/peak_*` (max) and (for GPU metrics) a `perf/active_avg_*` (mean over non-zero samples). Refcounted so nested patches are safe.
- **Aggregation** — `aggregate_system_metrics()` in [class_experiment.py:159-227](model_experiment/class_experiment.py#L159-L227) folds those columns into per-trial `avg_perf/*`, `peak_perf/*`, `active_avg_perf/*` and a global summary.
- **Runtime timing** — `format_time_hms`, `add_formatted_time_columns`, `add_runtime_summary_metrics` in [run_experiment.py:10-62](model_experiment/run_experiment.py#L10-L62) attach HH:MM:SS-formatted columns and a `summary_<output>.csv` with average `load_dataset_time_s`, `train_model_time_s`, `ray_put_time_s`, `ray_get_time_s`, `ray_overhead_time_s`.
- **Output filtering** — `--time` keeps time columns only; `--log_sys_usage` keeps `perf/*` + per-trial timings; both keep everything.

### SHM dataset path (`--use_shm`)

When `--use_shm` is set, concurrent trials share one preprocessed copy of the dataset instead of each loading from CSV:

- [hashfuc.py](model_experiment/hashfuc.py) — `make_dataset_key` / `make_shm_dataset_key` hash the data path + `mtime_ns` + preprocessing params (freq, start, normalize, fill_nan) into a stable cache key.
- [data_cache_actor.py](model_experiment/data_cache_actor.py) — `DataCacheActor` is a named `@ray.remote` actor that maps `dataset_key → ObjectRef`. `get_or_load_shm()` returns cache hits immediately and only runs `preprocess_to_shm` on miss; returns `cache_hit` and timing metadata.
- [shm_gluonts_dataset.py](model_experiment/shm_gluonts_dataset.py) — `preprocess_to_shm()` loads/normalizes/fills NaNs, places arrays in Plasma via `ray.put`. `ShmGluonTSDataset` is a GluonTS-compatible iterator over read-only mmap'd arrays. `ShmSafeObservedValuesIndicator` reuses the observed mask from the SHM dataset to skip recomputation. A `RegularGluonTSDataset` with the same preprocessing is also provided for apples-to-apples baselining without Ray overhead.

When `--use_shm` is off, each trial uses its model's normal per-trial loader.

### Supported Models

| `--model` key | Backend | Notes |
|---|---|---|
| `tide` | Darts | implemented |
| `tide_gluonts` | GluonTS | implemented |
| `dlinear` | Darts | implemented |
| `dlinear_gluonts` | GluonTS | implemented |
| `patchtst` | Darts | implemented |
| `patchtst_gluonts` | GluonTS | implemented |
| `itransformer_gluonts` | GluonTS | implemented |
| `chronos2` | chronos-forecasting ≥ 2.2 | implemented; supports full and LoRA fine-tuning |
| `timesfm` | TimesFM | registered in `model_map` but implementation file not in tree — selecting it errors |

### Adding a New Model

1. Create `model_experiment/models/<name>_experiment/<name>_experiment.py` subclassing `BaseRayTuneExperiment`.
2. Implement all three abstract methods: `load_data`, `create_train_function` (Ray Tune trainable closure), and `run_experiment` (orchestrates `build_search_space` → `build_tuner` → `tuner.fit` → `aggregate_system_metrics`).
3. Add config files under `model_experiment/configs/<name>_experiment/`.
4. Register in the `model_map` dict in [run_experiment.py:164-210](model_experiment/run_experiment.py#L164-L210) and add the key to the `--model` `choices` list.

## Slurm / Ray Dashboard

After `sbatch head.sh` (or `sbatch model_experiment/start.sh`), SSH tunnel to access the Ray dashboard:
```bash
ssh -L 8265:localhost:8265 <cluster-head-node>
# Then open http://localhost:8265
```

`start.sh` currently runs in single-node head-only mode — the `srun launchWorkers.sh` line is commented out. Uncomment it to bring up worker nodes on the rest of the Slurm allocation.
