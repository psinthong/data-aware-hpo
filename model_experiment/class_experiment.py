from abc import ABC, abstractmethod
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict

import pandas as pd
import ray
from ray import tune
from ray.tune.schedulers import FIFOScheduler


class ShmModeNotSupportedError(RuntimeError):
    """Raised when SHM mode is requested for a model without SHM support."""


class BaseRayTuneExperiment(ABC):

    _TUNE_RESERVED_KEYS = {
        "num_samples",
        "num_trials",
        "cpus_per_trial",
        "gpus_per_trial",
        "ordered_search",
    }
    _RESULT_COLUMNS_TO_REMOVE = [
        "checkpoint_dir_name",
        "done",
        "time_this_iter_s",
        "time_since_restore",
        "iterations_since_restore",
        "logdir",
    ]

    def __init__(self, name: str):
        self.name = name
        self.model_config: Dict[str, Any] = {}
        self.tune_config: Dict[str, Any] = {}
        self.results_df = None

    def _log_config_summary(self, label: str, config: Dict[str, Any]) -> None:
        keys = sorted(config.keys())
        preview = ", ".join(keys[:10])
        if len(keys) > 10:
            preview += ", ..."
        print(f"[{self.name}] {label} keys ({len(keys)}): {preview}")

    def load_model_config(self, config_path: str) -> Dict[str, Any]:

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Model config file not found: {config_path}")

        with open(config_path, 'r') as f:
            self.model_config = json.load(f)

        print(f"[{self.name}] Loaded model config from: {config_path}")
        self._log_config_summary("Model config", self.model_config)
        return self.model_config

    def load_tune_config(self, config_path: str) -> Dict[str, Any]:

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Tune config file not found: {config_path}")

        with open(config_path, 'r') as f:
            self.tune_config = json.load(f)

        forbidden_runtime_keys = {
            "num_samples",
            "num_trials",
            "max_concurrent_trials",
        }
        present_forbidden_keys = sorted(
            key for key in forbidden_runtime_keys if key in self.tune_config
        )
        if present_forbidden_keys:
            keys = ", ".join(present_forbidden_keys)
            raise ValueError(
                f"Tune config must not define runtime control keys: {keys}. "
                "Runtime controls are handled by run_experiment.py."
            )

        print(f"[{self.name}] Loaded tune config from: {config_path}")
        self._log_config_summary("Tune config", self.tune_config)
        return self.tune_config

    def _to_tune_search_param(self, param_name: str, config: Any) -> Any:
        if not isinstance(config, dict):
            return config

        param_type = config.get("type")
        if param_type is None:
            return config

        if param_type == "loguniform":
            return tune.loguniform(config["min"], config["max"])
        if param_type == "uniform":
            return tune.uniform(config["min"], config["max"])
        if param_type == "choice":
            return tune.choice(config["values"])
        if param_type == "randint":
            return tune.randint(config["min"], config["max"])
        if param_type == "grid_search":
            return tune.grid_search(config["values"])

        raise ValueError(f"Unknown tune type for '{param_name}': {param_type}")

    def build_search_space(self) -> Dict[str, Any]:
        search_space: Dict[str, Any] = {}

        for param, config in self.tune_config.items():
            if param in self._TUNE_RESERVED_KEYS:
                continue
            search_space[param] = self._to_tune_search_param(param, config)

        for key, value in self.model_config.items():
            if key not in search_space:
                search_space[key] = value

        self._log_config_summary("Search space", search_space)
        return search_space

    def get_tune_settings(self, max_concurrent: int = None, num_trials: int = None) -> Dict[str, int]:
        num_samples = (
            num_trials
            if num_trials is not None
            else 1
        )
        max_concurrent_trials = (
            max_concurrent
            if max_concurrent is not None
            else 1
        )
        return {
            "num_samples": num_samples,
            "cpus_per_trial": self.tune_config.get("cpus_per_trial", 1),
            "gpus_per_trial": self.tune_config.get("gpus_per_trial", 0),
            "max_concurrent_trials": max_concurrent_trials,
        }

    def build_resources(self, cpus_per_trial: int, gpus_per_trial: int) -> Dict[str, int]:
        resources = {"cpu": cpus_per_trial}
        if gpus_per_trial > 0:
            resources["gpu"] = gpus_per_trial
        return resources

    def _load_order_by_param_search(self):
        repo_root = Path(__file__).resolve().parent.parent
        scheduler_dir = repo_root / "ordered-scheduler"
        if str(scheduler_dir) not in sys.path:
            sys.path.insert(0, str(scheduler_dir))

        from search_alg_order import OrderByParamSearch

        return OrderByParamSearch

    def build_search_alg(self, use_ordered_search: bool = False, seed: int = None):
        """Build the trial-generating search algorithm.

        When ``seed`` is given, BOTH the ordered and unordered arms are seeded
        with it. Ray Tune's default (unseeded) generator is only used when
        ``seed`` is None, preserving the previous behaviour.

        Seeding both arms with the same value makes them draw the *same
        multiset* of trial configurations, differing only in dispatch order.
        That is what turns an ordered-vs-unordered comparison into a
        controlled experiment: any wall-clock difference is attributable to
        ordering rather than to having drawn different hyperparameters.
        """
        if not use_ordered_search:
            if seed is None:
                return None
            from ray.tune.search.basic_variant import BasicVariantGenerator

            print(f"[{self.name}] Using seeded BasicVariantGenerator (seed={seed})")
            return BasicVariantGenerator(random_state=seed)

        settings = self.tune_config.get("ordered_search")
        if settings is None:
            raise ValueError(
                "--use_ordered_search requires an 'ordered_search' block in tune config."
            )
        if not isinstance(settings, dict):
            raise ValueError("'ordered_search' in tune config must be an object.")

        key_path = settings.get("key_path")
        if isinstance(key_path, str):
            if not key_path.strip():
                raise ValueError("'ordered_search.key_path' must be a non-empty string.")
        elif isinstance(key_path, list):
            if not key_path or not all(
                isinstance(path, str) and path.strip() for path in key_path
            ):
                raise ValueError(
                    "'ordered_search.key_path' must be a non-empty string or list of strings."
                )
        else:
            raise ValueError(
                "ordered_search requires 'key_path' as a string or list of strings."
            )

        if "max_concurrent" in settings:
            print(
                f"[{self.name}] Ignoring ordered_search.max_concurrent; "
                "trial concurrency is controlled by the experiment runner."
            )

        ascending = settings.get("ascending", True)
        if not isinstance(ascending, (bool, list)):
            raise ValueError("'ordered_search.ascending' must be a bool or list of bools.")
        constant_grid_search = bool(settings.get("constant_grid_search", False))
        # An explicit --seed wins over any random_state in the tune config, so
        # that both arms of a paired run are guaranteed to share one seed.
        random_state = seed if seed is not None else settings.get("random_state", None)

        OrderByParamSearch = self._load_order_by_param_search()
        print(
            f"[{self.name}] Using OrderByParamSearch "
            f"key_path={key_path} ascending={ascending} max_concurrent=0 "
            f"random_state={random_state}"
        )
        return OrderByParamSearch(
            key_path=key_path,
            ascending=ascending,
            max_concurrent=0,
            constant_grid_search=constant_grid_search,
            random_state=random_state,
        )

    def build_tuner(
        self,
        train_fn: callable,
        resources: Dict[str, int],
        num_samples: int,
        max_concurrent_trials: int,
        param_space: Dict[str, Any],
        search_alg: Any = None,
    ):
        scheduler = FIFOScheduler()
        tune_config_kwargs = {
            "scheduler": scheduler,
            "num_samples": num_samples,
            "max_concurrent_trials": max_concurrent_trials,
        }
        if search_alg is not None:
            # Tune enforces max_concurrent_trials only for Searcher subclasses;
            # for a BasicVariantGenerator (the seeded path, OrderByParamSearch)
            # it logs a warning and ignores it, so trials fill every free GPU.
            # That generator has its own limit -- set it here.
            from ray.tune.search.basic_variant import BasicVariantGenerator

            if isinstance(search_alg, BasicVariantGenerator) and max_concurrent_trials:
                search_alg.max_concurrent = max_concurrent_trials
            tune_config_kwargs["search_alg"] = search_alg

        return tune.Tuner(
            tune.with_resources(
                tune.with_parameters(train_fn),
                resources=resources,
            ),
            tune_config=tune.TuneConfig(**tune_config_kwargs),
            param_space=param_space,
        )

    def init_ray(self) -> None:
        ray.shutdown()
        head_node = os.environ.get("HEAD_NODE")
        ray_port = os.environ.get("RAY_PORT")
        if head_node and ray_port:
            ray.init(
                address=f"{head_node}:{ray_port}",
                _node_ip_address=head_node,
            )
        else:
            # include_dashboard=False: this codebase reads results from the
            # output CSVs, never the dashboard UI, and ray.init()'s default
            # dashboard startup can crash on an environment where Ray's
            # dashboard module's own (optional, unrelated) telemetry import
            # is broken -- taking the whole init down with it. Observed on
            # gluonts-env: `ImportError: cannot import name 'metrics' from
            # 'opentelemetry'` inside ray/dashboard/modules/aggregator, which
            # then leaves the raylet never registering.
            ray.init(include_dashboard=False)

    def aggregate_system_metrics(self, result_grid: Any, log_sys_usage: bool) -> Dict[str, Any]:
        if not log_sys_usage:
            return {}

        avg_metrics = []
        peak_metrics = []
        active_avg_metrics = []

        for result in result_grid:
            metrics_df = result.metrics_dataframe
            if metrics_df is None:
                avg_metrics.append({})
                peak_metrics.append({})
                active_avg_metrics.append({})
                continue

            sys_cols = [c for c in metrics_df.columns if c.startswith("perf/")]
            avg_cols = [
                c
                for c in sys_cols
                if not c.startswith("perf/peak_")
                and not c.startswith("perf/active_avg_")
            ]
            peak_cols = [c for c in sys_cols if c.startswith("perf/peak_")]
            active_avg_cols = [
                c for c in sys_cols if c.startswith("perf/active_avg_")
            ]

            if avg_cols:
                avg_metrics.append(
                    {f"avg_{k}": v for k, v in metrics_df[avg_cols].mean().to_dict().items()}
                )
            else:
                avg_metrics.append({})

            if peak_cols:
                peak_metrics.append(
                    {
                        f"peak_perf/{k.removeprefix('perf/peak_')}": v
                        for k, v in metrics_df[peak_cols].max().to_dict().items()
                    }
                )
            else:
                peak_metrics.append({})

            if active_avg_cols:
                active_avg_metrics.append(
                    {
                        f"active_avg_perf/{k.removeprefix('perf/active_avg_')}": v
                        for k, v in metrics_df[active_avg_cols].mean().to_dict().items()
                    }
                )
            else:
                active_avg_metrics.append({})

        global_avg_metrics: Dict[str, Any] = {}
        if avg_metrics:
            avg_df = pd.DataFrame(avg_metrics)
            global_avg_metrics = avg_df.mean().to_dict()

        if peak_metrics:
            peak_df = pd.DataFrame(peak_metrics)
            global_avg_metrics.update(peak_df.max().to_dict())

        if active_avg_metrics:
            active_avg_df = pd.DataFrame(active_avg_metrics)
            global_avg_metrics.update(active_avg_df.mean().to_dict())

        return global_avg_metrics

    def cleanup_results_dataframe(self, results_df: pd.DataFrame) -> pd.DataFrame:
        removable = [c for c in self._RESULT_COLUMNS_TO_REMOVE if c in results_df.columns]
        if removable:
            results_df = results_df.drop(columns=removable)
        return results_df

    def _select_train_function(
        self,
        data_path: str,
        use_shm: bool,
        **kwargs,
    ) -> callable:
        if use_shm:
            create_shm_train_function = self._get_shm_train_function_factory()
            print(f"[{self.name}] Using SHM-backed dataset with actor caching")
            return create_shm_train_function(data_path, **kwargs)

        return self.create_train_function(data_path, **kwargs)

    def _get_shm_train_function_factory(self) -> callable:
        create_shm_train_function = getattr(self, "create_train_function_shm", None)
        if callable(create_shm_train_function):
            return create_shm_train_function

        raise ShmModeNotSupportedError(
            f"{self.name} does not implement SHM mode. "
            "--use_shm was requested, but this experiment class has no "
            "create_train_function_shm(data_path, **kwargs) function. "
            "Run without --use_shm, or add create_train_function_shm() for this model."
        )

    def _collect_tune_results(self, result_grid: Any, log_sys_usage: bool) -> Dict[str, Any]:
        self.results_df = self.cleanup_results_dataframe(result_grid.get_dataframe())
        global_avg_metrics = self.aggregate_system_metrics(result_grid, log_sys_usage)

        print(f"\n[{self.name}] Experiment completed!")
        print(f"[{self.name}] Results:")
        print(self.results_df)

        return {
            "results_df": self.results_df,
            "global_avg_metrics": global_avg_metrics,
        }

    def run_experiment(
        self,
        data_path: str,
        output_file: str = None,
        time_tracking: bool = False,
        log_sys_usage: bool = False,
        max_concurrent: int = None,
        num_trials: int = None,
        use_shm: bool = False,
        use_ordered_search: bool = False,
        seed: int = None,
        **kwargs,
    ) -> Dict[str, Any]:
        search_space = self.build_search_space()
        tune_settings = self.get_tune_settings(
            max_concurrent=max_concurrent,
            num_trials=num_trials,
        )
        if use_shm:
            self._get_shm_train_function_factory()

        self.init_ray()

        train_fn = self._select_train_function(
            data_path,
            use_shm=use_shm,
            **kwargs,
        )

        resources = self.build_resources(
            tune_settings["cpus_per_trial"],
            tune_settings["gpus_per_trial"],
        )
        search_alg = self.build_search_alg(
            use_ordered_search=use_ordered_search, seed=seed
        )
        tuner = self.build_tuner(
            train_fn=train_fn,
            resources=resources,
            num_samples=tune_settings["num_samples"],
            max_concurrent_trials=tune_settings["max_concurrent_trials"],
            # "train_seed" (not "seed" -- timesfm_experiment.py already reads
            # config["seed"] for an unrelated dataset-windowing seed that
            # defaults to 42) reaches every trial's config so a model's
            # train_fn can seed torch/numpy/random before training. This is
            # separate from `seed` above, which only controls which configs
            # Ray Tune draws -- without this, two trials sharing the same
            # drawn config (baseline vs SHM) still diverge on unrelated
            # random weight init / dropout / batch-shuffle draws.
            param_space={**search_space, "log_sys_usage": log_sys_usage,
                         "train_seed": seed},
            search_alg=search_alg,
        )

        return self._collect_tune_results(tuner.fit(), log_sys_usage)

    @abstractmethod
    def load_data(self, data_path: str, **kwargs) -> Any:
        raise NotImplementedError

    @abstractmethod
    def create_train_function(self, data_path: str, **kwargs) -> callable:
        raise NotImplementedError
