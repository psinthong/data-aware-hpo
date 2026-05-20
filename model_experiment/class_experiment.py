from abc import ABC, abstractmethod
import json
import os
from typing import Any, Dict

import pandas as pd
import ray
from ray import tune
from ray.tune.schedulers import FIFOScheduler


class BaseRayTuneExperiment(ABC):

    _TUNE_RESERVED_KEYS = {
        "num_samples",
        "cpus_per_trial",
        "gpus_per_trial",
        "max_concurrent_trials",
    }
    _RESULT_COLUMNS_TO_REMOVE = [
        "checkpoint_dir_name",
        "done",
        "training_iteration",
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
            else self.tune_config.get("num_samples", 1)
        )
        max_concurrent_trials = (
            max_concurrent
            if max_concurrent is not None
            else self.tune_config.get("max_concurrent_trials", 1)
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

    def build_tuner(
        self,
        train_fn: callable,
        resources: Dict[str, int],
        num_samples: int,
        max_concurrent_trials: int,
        param_space: Dict[str, Any],
    ):
        scheduler = FIFOScheduler()
        return tune.Tuner(
            tune.with_resources(
                tune.with_parameters(train_fn),
                resources=resources,
            ),
            tune_config=tune.TuneConfig(
                scheduler=scheduler,
                num_samples=num_samples,
                max_concurrent_trials=max_concurrent_trials,
            ),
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
            ray.init()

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
    
    @abstractmethod
    def load_data(self, data_path: str, **kwargs) -> Any:
        raise NotImplementedError
    
    @abstractmethod
    def create_train_function(self, data_path: str, **kwargs) -> callable:
        raise NotImplementedError
    
    @abstractmethod
    def run_experiment(self, data_path: str, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError
