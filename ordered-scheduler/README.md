# OrderByParamSearch

`OrderByParamSearch` is a custom Ray Tune search algorithm that executes trials in a deterministic order based on one or more config values.

Main implementation: [`search_alg_order.py`](search_alg_order.py)

## How It Works

`OrderByParamSearch` extends Ray Tune's `BasicVariantGenerator`. Instead of suggesting trials randomly, it:

1. Generates all trial configurations from the search space.
2. Sorts configurations by the configured key path or key paths.
3. Queues the sorted trials and suggests them to Ray Tune in that order.

This is useful when you want to prioritize trials, such as running smaller workloads first or grouping trials by data frequency before batch size.

## Single-Key Usage

If your script is outside this directory, add `ordered-scheduler/` to `PYTHONPATH` or insert that directory into `sys.path` before importing.

```python
from search_alg_order import OrderByParamSearch

search_alg = OrderByParamSearch(
    key_path="batch_size",
    ascending=True,
    max_concurrent=0,
)

tuner = tune.Tuner(
    train_fn,
    tune_config=tune.TuneConfig(
        search_alg=search_alg,
        num_samples=8,
    ),
    param_space=config,
)
results = tuner.fit()
```

This runs smaller `batch_size` values first.

## Multi-Key Usage

`key_path` can also be a list. The earlier keys have higher priority.

```python
search_alg = OrderByParamSearch(
    key_path=["freq", "batch_size"],
    ascending=[False, True],
    max_concurrent=0,
)
```

This means:

1. Sort by `freq` descending first.
2. When `freq` is the same, sort by `batch_size` ascending.

You can also use nested config paths with dot notation:

```python
search_alg = OrderByParamSearch(
    key_path=["model.freq", "trainer.batch_size"],
    ascending=[False, True],
)
```

Missing values are always placed last, regardless of sort direction.

## Configuration Parameters

- `key_path`: string or list of strings. Examples: `"batch_size"`, `"model.lr"`, `["freq", "batch_size"]`.
- `ascending`: boolean or list of booleans. One boolean applies to every key; a list lets each key use its own direction.
- `max_concurrent`: maximum active trials controlled by the searcher. Use `0` for unlimited suggestions and let Ray Tune resources decide concurrency.
- `constant_grid_search`: passed through to Ray Tune variant generation.
- `random_state`: random seed or NumPy random generator for reproducible variant generation.

## model_experiment Tune Config

`model_experiment` can use this scheduler with `--use_ordered_search`.

Single key:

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
    "key_path": ["freq", "batch_size"],
    "ascending": [false, true]
  }
}
```

Then run:

```bash
python model_experiment/run_experiment.py \
  --model dlinear_gluonts \
  --data model_experiment/dataset/synthetic_0p01gb.csv \
  --use_ordered_search
```

## Results

The following images show the original single-key behavior.

Ascending:

![Ascending Order Result](../image/raytune_seach_alg_order/1.png)

Descending:

![Descending Order Result](../image/raytune_seach_alg_order/2.png)
