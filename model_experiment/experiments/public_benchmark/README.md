# Public-benchmark experiment: baseline vs. SHM HPO

Runs the same Ray Tune search twice on a public long-term forecasting dataset:

- **baseline**: every trial parses the CSV itself
- **SHM**: the parsed dataset is shared zero-copy through Ray's object store (`--use_shm`)

It then checks that SHM was really used and that both arms reached the same result.

## Datasets

Use the TSLib / Autoformer CSVs (`date, <variables…>, OT`), distributed with
[Time-Series-Library](https://github.com/thuml/Time-Series-Library) and
[PatchTST](https://github.com/yuqinie98/PatchTST).

| `--dataset` | File | Rows × variables | Frequency | Training split used |
|---|---|---|---|---|
| `ETTm1` | `ETTm1.csv` | 69,680 × 7 | 15 min | first 12 months (34,560 rows) |
| `ECL` | `electricity.csv` | 26,304 × 321 | 1 h | first 70% |
| `Traffic` | `traffic.csv` | 17,544 × 862 | 1 h | first 70% |

The model settings and search space are the same as in the synthetic-data study: `configs/<model>_experiment/example_{model,tune}_config.json`, the same 40 trials, 4 concurrent, and seed 1234. Only the data handling differs:

- Each dataset is used at its native frequency, with no resampling. The synthetic study's `freq` search and `ordered_search` are dropped, because resampling would turn one public dataset into several cached copies. This follows standard practice (TSLib, TFB), where the frequency is never tuned.
- Only the training split is used, with the TSLib/TFB split boundaries.
- The horizon is set with `--horizon` (default 96, the same as the synthetic study).

On first use the training split is written to `train/<dataset>_train.csv` next to the raw file, and every later run reuses it.

## Run

From `model_experiment/`, in the `ray_stable` environment (`requirements.txt`; use `ray_timesfm` for `timesfm`):

```bash
python experiments/public_benchmark/run_public.py \
    --model patchtst_gluonts --dataset ETTm1 --data_path /path/to/ETTm1.csv
```

`--data_path` takes either the CSV itself or the directory that contains it. Optional flags and their defaults:

| Flag | Default |
|---|---|
| `--arm` | `both` (also `baseline`, `shm` or `check`) |
| `--num_trials` | 40 |
| `--max_concurrent` | 4 |
| `--seed` | 1234 |
| `--horizon` | 96 |
| `--output_dir` | `experiments/public_benchmark/results-public` |
| `--model_config` | the model's `example_model_config.json`. Override it to point `model_id` at a local checkpoint, for `timesfm` and `chronos2` on offline nodes |

`--arm both` runs the two arms back-to-back, which is fine for checking correctness. **For timing numbers, run each arm separately** (`--arm baseline`, `--arm shm`, ideally as separate jobs), then `--arm check`. Whichever arm runs second on a warm node inherits the first arm's Ray, import and CUDA warm-up. In our smoke test, that alone made the second arm look 70% faster.

On Slurm, `reproduce.sh` submits every model × dataset × arm (run it from this directory):

```bash
DATA_PATH=/data/tslib CONDA_ENV=ray_stable TIMESFM_ENV=ray_timesfm ./reproduce.sh   # DRY_RUN=1 to preview
# when all jobs have finished:
for m in patchtst_gluonts dlinear_gluonts tide_gluonts timesfm chronos2; do
  for d in ETTm1 ECL Traffic; do python run_public.py --model $m --dataset $d --arm check; done
done
```

## Output

`<output_dir>/<dataset>/<model>/` contains:

- `baseline.csv` and `shm.csv`: one row per trial
- `summary_baseline.csv` and `summary_shm.csv`: one row per arm
- `model_config.json` and `tune_config.json`: the exact configs used

With `--arm both` or `--arm check`, the script exits non-zero unless all of these hold:

1. The SHM arm parsed the CSV exactly once (`ray_cache_hit == 0` on one trial only).
2. Both arms sampled the same set of hyperparameter configs.
3. Both arms picked the same best trial.

## Adding a model or dataset

- **Model:** any SHM-capable model registered in `experiment_registry.py` works as-is, using its `example_*_config.json` files.
- **Dataset:** add one row to `DATASETS` in `run_public.py`, giving the file name, native frequency and training split.
