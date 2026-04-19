# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Data-aware HPO is a Ray Tune hyperparameter optimization framework for distributed time-series forecasting experiments on Slurm-managed HPC clusters. It includes a custom deterministic search algorithm (`OrderByParamSearch`) and supports multiple time-series forecasting models via a pluggable architecture.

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
  --log_sys_usage \
  --time

# Generate synthetic traffic data for testing
python model_experiment/generate_traffic.py \
  --repeats 200 \
  --output synthetic_traffic_1gb.csv \
  --freq min

# Submit distributed job to Slurm (model experiments)
sbatch model_experiment/start.sh

# Submit Ray head node job to Slurm (root-level demos)
sbatch head.sh

# Test basic Ray Tune
python test_raytune.py
python ray_tune_pytorch.py
```

## Architecture

### Two-Tier Structure

**Root level** contains standalone examples:
- `ray_tune_pytorch.py` — CIFAR-10 training with custom search algorithm
- `search_alg_order.py` — `OrderByParamSearch` class (extends Ray's `BasicVariantGenerator`)
- `head.sh` / `launchWorkers.sh` — Slurm scripts for Ray head/worker nodes

**`model_experiment/`** contains the production HPO framework:
- `run_experiment.py` — CLI entry point; registers models in `model_map`, resolves paths, invokes experiment classes
- `class_experiment.py` — `BaseRayTuneExperiment` abstract base class (config loading, search space construction, Tuner creation, results export)
- `models/<name>_experiment/` — One subclass per model implementing `create_train_function()`
- `configs/<name>_experiment/` — Two JSON files per model: `example_model_config.json` (fixed params) + `example_tune_config.json` (search space)
- `utils/patch_util_monitor.py` — Patches Ray's `UtilizationTracker` to track peak system metrics

### Data Flow

```
start.sh → run_experiment.py
  → ModelExperimentClass.load_model_config() + load_tune_config()
  → build_search_space()          # merges tune config keys into model config
  → create_train_function()       # model-specific training closure
  → build_tuner()                 # Ray Tuner with OrderByParamSearch
  → tuner.fit()
  → aggregate_system_metrics() + CSV export
```

### Config System

Tune configs use standard Ray Tune `param_space` syntax with special reserved keys:
- `num_samples`, `cpus_per_trial`, `gpus_per_trial`, `max_concurrent_trials`

`build_search_space()` merges the tune config's `param_space` values into the model config dict, so any key in the tune config overrides its counterpart in the model config.

### OrderByParamSearch Algorithm

`search_alg_order.py` / `OrderByParamSearch`:
- Pre-generates all trial variants at startup, sorts them by a specified `key_path` (supports nested dot-notation paths)
- Serves trials from a queue respecting `max_concurrent` limits
- Use `ascending=True/False` to control order direction

### Supported Models

| `--model` key | Implementation |
|---|---|
| `tide` | Darts library |
| `tide_gluonts` | GluonTS wrapper |
| `dlinear` | Darts library |
| `dlinear_gluonts` | GluonTS wrapper |
| `patchtst` | Darts library |
| `patchtst_gluonts` | GluonTS wrapper |
| `itransformer_gluonts` | GluonTS wrapper |
| `chronos2`, `timesfm` | Declared but gitignored (in development) |

### Adding a New Model

1. Create `model_experiment/models/<name>_experiment/<name>_experiment.py` subclassing `BaseRayTuneExperiment`
2. Implement `create_train_function()` returning a Ray Tune trainable
3. Add config files under `model_experiment/configs/<name>_experiment/`
4. Register in the `model_map` dict in `run_experiment.py`

## Slurm / Ray Dashboard

After `sbatch head.sh`, SSH tunnel to access the Ray dashboard:
```bash
ssh -L 8265:localhost:8265 <cluster-head-node>
# Then open http://localhost:8265
```

Worker nodes are launched via `launchWorkers.sh` which is called inside `head.sh`.
