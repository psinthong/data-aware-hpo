# Data-Aware HPO

Quick start for running time-series HPO experiments in this repository. This page keeps the shortest path to a successful run; detailed CLI, config, SHM, model, ordered-scheduler, and slurm notes live in the linked reference docs.

Repository layout:

- [`model_experiment/`](model_experiment): main experiment framework and model implementations
- [`ordered-scheduler/`](ordered-scheduler): custom Ray Tune search algorithm for ordered trials
- [`slurm/`](slurm): standalone Ray Tune + slurm examples

## 1. Create the Environment

Create the `ray_stable` conda environment and install the project dependencies:

```bash
conda create -n ray_stable python=3.10.19 -y
conda activate ray_stable
python -m pip install --upgrade pip
pip install -r requirements.txt
```

TimesFM 2.5 needs a separate environment because it requires
`transformers==5.9.0`, while `chronos-forecasting` and `granite-tsfm` currently
require `transformers<5`.
The TimesFM environment still installs `gluonts` because the shared
`utils/data_shm` preprocessing helpers are reused by TimesFM.

```bash
conda create -n ray_timesfm python=3.11 -y
conda activate ray_timesfm
python -m pip install --upgrade pip
pip install -r requirements-timesfm.txt
```

Check the TimesFM dependency:

```bash
python - <<'PY'
from transformers import TimesFm2_5ModelForPrediction
print(TimesFm2_5ModelForPrediction)
PY
```

Check that the CLI starts:

```bash
python model_experiment/run_experiment.py --help
```

## 2. Generate a Small Dataset

Create a small synthetic CSV first. It is fast to generate and useful for confirming that the full pipeline works.

```bash
cd model_experiment
python generate_dataset.py \
  --gbyte 0.01 \
  --columns 50 \
  --freq min \
  --output dataset/synthetic_0p01gb.csv
```

The generated CSV has a `date` column plus time-series value columns. Supported frequencies include `s`, `sec`, `second`, `min`, `h`, and `d`.

## 3. Run Your First Experiment

Run a small GluonTS DLinear smoke experiment:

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

If the command finishes, the experiment runner, configs, model registry, data loader, and Ray Tune path are working.

Outputs are written next to the requested result file:

- `results/dlinear_gluonts/quickstart.csv`
- `results/dlinear_gluonts/summary_quickstart.csv`

## 4. Use the Wrapper Script

For repeated runs, edit [`model_experiment/run_experiment.sh`](model_experiment/run_experiment.sh), then run it from inside `model_experiment/`:

```bash
bash run_experiment.sh
```

The wrapper selects config paths with this pattern:

```text
configs/<model>_experiment/example_model_config.json
configs/<model>_experiment/example_tune_config.json
```

## 5. Pick a Model

Common model keys:

```text
dlinear
tide
patchtst
dlinear_gluonts
tide_gluonts
patchtst_gluonts
timesfm
chronos2
```

Use `ray_timesfm` for `timesfm`. Use `ray_stable` for the other models.

Each model has:

- `example_model_config.json` for fixed/default model settings
- `example_tune_config.json` for search space and Ray resources

See [`model_experiment/README.md`](model_experiment/README.md) for the full model table and config guide.

## 6. Optional: SHM Mode

Use SHM mode when several trials repeatedly load and preprocess the same large dataset. Current models with SHM support are `dlinear_gluonts`, `tide_gluonts`, `patchtst_gluonts`, `timesfm`, and `chronos2`.

```bash
python run_experiment.py \
  --model dlinear_gluonts \
  --data dataset/synthetic_0p01gb.csv \
  --max_concurrent 2 \
  --num_trials 4 \
  --use_shm \
  --time
```

If `--use_shm` is requested for a model that does not implement SHM support, the run exits with a clear error instead of silently falling back to normal CSV loading.

## 7. Optional: Ordered Scheduler

Enable deterministic trial ordering:

```bash
python run_experiment.py \
  --model dlinear_gluonts \
  --data dataset/synthetic_0p01gb.csv \
  --use_ordered_search
```

Configure the order in the model tune config:

```json
{
  "ordered_search": {
    "key_path": ["freq", "batch_size"],
    "ascending": [false, true]
  }
}
```

See [`ordered-scheduler/README.md`](ordered-scheduler/README.md) for details.

## 8. Optional: Run on slurm

For the standalone Ray Tune + slurm example, run from the repository root:

```bash
sbatch slurm/head.sh
```

See [`slurm/README.md`](slurm/README.md) for the standalone slurm scripts.

## 9. More Documentation

- [`model_experiment/README.md`](model_experiment/README.md): full framework, CLI, config, model, output, and SHM reference
- [`ordered-scheduler/README.md`](ordered-scheduler/README.md): ordered search, including multi-key ordering
- [`slurm/README.md`](slurm/README.md): Ray Tune with slurm
