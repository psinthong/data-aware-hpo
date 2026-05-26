"""
Chronos-2 Ray Tune Experiment
Uses pipeline.fit() API from chronos-forecasting >= 2.2
Reference: chronos-2-quickstart.ipynb (Fine-Tuning section)
"""
import math
import os
import shutil
import tempfile
import time
import warnings
from typing import Any, Dict, List

import numpy as np
import pandas as pd

import ray
from ray import tune

from class_experiment import BaseRayTuneExperiment
from data_cache_actor import DataCacheActor
from hashfuc import make_shm_dataset_key
from shm_chronos2_dataset import (
    load_csv_to_chronos2_shm,
    shm_refs_to_chronos2_inputs,
)
from utils.patch_util_monitor import patch_util_monitor

try:
    from chronos import BaseChronosPipeline, Chronos2Pipeline
except ImportError as e:
    raise ImportError(
        "Chronos-2 dependencies are missing. Install with: "
        "pip install 'chronos-forecasting>=2.2'"
    ) from e


class Chronos2Experiment(BaseRayTuneExperiment):

    CACHE_ACTOR_NAME = "Chronos2_DataCache"

    def __init__(self):
        super().__init__(name="Chronos2")
        self._cache_actor = None

    def load_data(self, data_path: str, **kwargs) -> Any:
        """Load data and prepare train_inputs for pipeline.fit() (regular mode)."""
        date_column = kwargs.get('date_column', self.model_config.get('date_column', 'date'))
        target_column = kwargs.get('target_column', self.model_config.get('target_column', None))

        print(f"[{self.name}] Loading data from: {data_path}")
        df = pd.read_csv(data_path, parse_dates=[date_column])
        df.set_index(date_column, inplace=True)

        if target_column is None or target_column not in df.columns:
            target_column = df.columns[-1]

        covariate_cols = [c for c in df.columns if c != target_column]

        print(f"[{self.name}] Target: {target_column}, Covariates: {len(covariate_cols)} columns")
        print(f"[{self.name}] Shape: {df.shape}")

        train_inputs = [{
            "target": df[target_column].values.astype(np.float32),
            "past_covariates": {
                col: df[col].values.astype(np.float32) for col in covariate_cols
            },
        }]

        print(f"[{self.name}] Prepared {len(train_inputs)} series, "
              f"{len(train_inputs[0]['target'])} timesteps")

        return train_inputs

    def _resolve_model_path(self, model_id: str) -> str:
        """Resolve model_id to local path or HuggingFace hub ID.

        Priority:
        1. Relative path ("./chronos-2") → absolute from this file's dir
        2. Folder name ("chronos-2") → look in same dir as this file
        3. HuggingFace hub ID ("amazon/chronos-2") → use as-is
        """
        if model_id.startswith("./") or model_id.startswith("../"):
            current_dir = os.path.dirname(os.path.abspath(__file__))
            return os.path.join(current_dir, model_id.lstrip("./"))

        if not model_id.startswith("/") and "/" not in model_id:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            local_path = os.path.join(current_dir, model_id)
            if os.path.exists(local_path):
                return local_path

        return model_id

    def _calculate_max_steps(self, num_samples, batch_size, num_epochs):
        """Calculate max_steps from a sampled-window budget, matching TimesFM."""
        steps_per_epoch = math.ceil(num_samples / batch_size)
        max_steps = steps_per_epoch * num_epochs

        print(f"[{self.name}] Epoch simulation:")
        print(f"  num_samples={num_samples}, batch_size={batch_size}, steps/epoch={steps_per_epoch}")
        print(f"  num_epochs={num_epochs} -> max_steps={max_steps}")

        return max_steps

    def _get_or_create_cache_actor(self):
        actor = DataCacheActor.options(
            name=self.CACHE_ACTOR_NAME,
            get_if_exists=True,
        ).remote()
        self._cache_actor = actor
        return actor

    def _build_shm_loader_kwargs(self, data_path: str, config: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        mc = self.model_config
        date_column = kwargs.get("date_column", config.get("date_column", mc.get("date_column", "date")))
        target_column = (
            kwargs.get("target_column")
            or config.get("target_column")
            or mc.get("target_column")
        )
        covariate_cols = (
            kwargs.get("covariate_cols")
            if kwargs.get("covariate_cols") is not None
            else config.get("covariate_cols", mc.get("covariate_cols"))
        )

        # Resolve target_column and covariate_cols from the CSV header so the
        # cache key is concrete and the SHM adapter has the real column names
        # on cache hit. Header-only read is ~ms.
        if target_column is None or covariate_cols is None:
            header_df = pd.read_csv(data_path, nrows=0)
            all_cols = [c for c in header_df.columns if c != date_column]
            if target_column is None or target_column not in all_cols:
                target_column = all_cols[-1] if all_cols else None
            if covariate_cols is None:
                covariate_cols = [c for c in all_cols if c != target_column]

        return {
            "date_column": date_column,
            "target_column": target_column,
            "covariate_cols": covariate_cols,
            "freq": kwargs.get("freq", config.get("freq", mc.get("freq", None))),
            "normalize": bool(kwargs.get("normalize", config.get("normalize", mc.get("normalize", False)))),
            "fill_nan": bool(kwargs.get("fill_nan", config.get("fill_nan", mc.get("fill_nan", True)))),
            "apply_resample": bool(kwargs.get("apply_resample", config.get("apply_resample", mc.get("apply_resample", False)))),
        }

    def _build_shm_dataset_key(self, data_path: str, loader_kwargs: Dict[str, Any]) -> str:
        return make_shm_dataset_key(
            data_path=data_path,
            freq=loader_kwargs["freq"] or "none",
            normalize=loader_kwargs["normalize"],
            fill_nan=loader_kwargs["fill_nan"],
            apply_resample=loader_kwargs["apply_resample"],
            extra={
                "model": "chronos2",
                "target_column": loader_kwargs["target_column"],
                "covariate_cols": loader_kwargs["covariate_cols"],
                "date_column": loader_kwargs["date_column"],
            },
        )

    def _fit_pipeline(
        self,
        train_inputs: List[Dict[str, Any]],
        config: Dict[str, Any],
        collected_metrics: Dict[str, Any],
    ) -> None:
        """Run BaseChronosPipeline.from_pretrained + pipeline.fit.

        Mutates ``collected_metrics`` in place with model parameter counts,
        ``train_model_time_s``, ``num_steps``, ``finetune_mode``, and
        (for LoRA) ``trainable_parameters``. Catches all training errors and
        records ``failed`` / ``error_type`` / ``error`` so Ray Tune still
        sees a completed trial.
        """
        import torch

        model_config = self.model_config

        model_id = config.get("model_id", model_config.get("model_id", "amazon/chronos-2"))
        prediction_length = config.get("prediction_length", model_config.get("prediction_length", 96))
        num_steps = config.get("num_steps", model_config.get("num_steps", 1000))
        batch_size = config.get("batch_size", model_config.get("batch_size", 32))
        lr = config.get("lr", model_config.get("lr", 1e-5))
        finetune_mode = config.get("finetune_mode", model_config.get("finetune_mode", "full"))
        logging_steps = config.get("logging_steps", model_config.get("logging_steps", 100))
        context_length = config.get("context_length", model_config.get("context_length", None))
        min_past = config.get("min_past", model_config.get("min_past", None))
        num_epochs = config.get("num_epochs", model_config.get("num_epochs", None))
        num_samples = config.get("num_samples", model_config.get("num_samples", 5000))

        if num_epochs is not None:
            num_steps = self._calculate_max_steps(num_samples, batch_size, num_epochs)

        model_id = self._resolve_model_path(model_id)
        device_map = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"[{self.name}] Loading model: {model_id} on {device_map}")
        print(f"[{self.name}] Training: {num_steps} steps, batch_size={batch_size}, "
              f"lr={lr}, mode={finetune_mode}")

        train_start = None
        try:
            pipeline: Chronos2Pipeline = BaseChronosPipeline.from_pretrained(
                model_id, device_map=device_map
            )

            total_params = sum(p.numel() for p in pipeline.model.parameters())
            collected_metrics["model_parameters"] = total_params
            collected_metrics["num_steps"] = num_steps
            collected_metrics["finetune_mode"] = finetune_mode

            tmpdir = tempfile.mkdtemp(prefix="chronos2_")
            try:
                train_start = time.perf_counter()
                finetuned_pipeline = pipeline.fit(
                    inputs=train_inputs,
                    prediction_length=prediction_length,
                    num_steps=num_steps,
                    learning_rate=lr,
                    batch_size=batch_size,
                    finetune_mode=finetune_mode,
                    logging_steps=logging_steps,
                    context_length=context_length,
                    min_past=min_past,
                    output_dir=tmpdir,
                )
                collected_metrics["train_model_time_s"] = time.perf_counter() - train_start
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)

            if finetune_mode == "lora":
                trainable_params = sum(
                    p.numel() for p in finetuned_pipeline.model.parameters() if p.requires_grad
                )
                collected_metrics["trainable_parameters"] = trainable_params

        except Exception as exc:
            if "train_model_time_s" not in collected_metrics and train_start is not None:
                collected_metrics["train_model_time_s"] = time.perf_counter() - train_start
            collected_metrics["failed"] = 1
            collected_metrics["error_type"] = type(exc).__name__
            collected_metrics["error"] = str(exc)[:500]

    def create_train_function(self, data_path: str, **kwargs) -> callable:

        def train_fn(config):
            warnings.filterwarnings("ignore", category=DeprecationWarning)

            restore_monitor = None
            if config.get("log_sys_usage", False):
                restore_monitor = patch_util_monitor()

            try:
                collected_metrics: Dict[str, Any] = {}

                load_start = time.perf_counter()
                train_inputs = self.load_data(data_path, **kwargs)
                collected_metrics["load_dataset_time_s"] = time.perf_counter() - load_start

                self._fit_pipeline(train_inputs, config, collected_metrics)

                tune.report(collected_metrics)
            finally:
                if restore_monitor is not None:
                    restore_monitor()

        return train_fn

    def create_train_function_shm(self, data_path: str, **kwargs) -> callable:
        cache_actor = self._get_or_create_cache_actor()

        def train_fn(config):
            warnings.filterwarnings("ignore", category=DeprecationWarning)

            restore_monitor = None
            if config.get("log_sys_usage", False):
                restore_monitor = patch_util_monitor()

            try:
                loader_kwargs = self._build_shm_loader_kwargs(data_path, config, **kwargs)
                dataset_key = self._build_shm_dataset_key(data_path, loader_kwargs)

                load_start = time.perf_counter()
                entry = ray.get(
                    cache_actor.get_or_load_shm.remote(
                        dataset_key,
                        data_path,
                        load_csv_to_chronos2_shm,
                        loader_kwargs,
                    )
                )

                train_inputs, ray_get_time_s = shm_refs_to_chronos2_inputs(
                    entry["shm_refs"], loader_kwargs["covariate_cols"]
                )

                ray_put_time_s = float(entry.get("request_ray_put_time_s", 0.0))
                ray_overhead_time_s = ray_put_time_s + ray_get_time_s
                load_dataset_time_s = time.perf_counter() - load_start

                collected_metrics: Dict[str, Any] = {
                    "dataset_key": dataset_key,
                    "load_dataset_time_s": load_dataset_time_s,
                    "ray_put_time_s": ray_put_time_s,
                    "ray_get_time_s": ray_get_time_s,
                    "ray_overhead_time_s": ray_overhead_time_s,
                    "ray_cache_hit": int(bool(entry.get("cache_hit", False))),
                }

                self._fit_pipeline(train_inputs, config, collected_metrics)

                tune.report(collected_metrics)
            finally:
                if restore_monitor is not None:
                    restore_monitor()

        return train_fn

    def run_experiment(
        self,
        data_path: str,
        output_file: str = None,
        time_tracking: bool = False,
        log_sys_usage: bool = False,
        max_concurrent: int = None,
        num_trials: int = None,
        use_shm: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        search_space = self.build_search_space()
        tune_settings = self.get_tune_settings(
            max_concurrent=max_concurrent,
            num_trials=num_trials,
        )

        self.init_ray()

        if use_shm:
            print(f"[{self.name}] Using SHM-backed dataset with actor caching")
            train_fn = self.create_train_function_shm(data_path, **kwargs)
        else:
            train_fn = self.create_train_function(data_path, **kwargs)

        resources = self.build_resources(
            tune_settings["cpus_per_trial"],
            tune_settings["gpus_per_trial"],
        )
        tuner = self.build_tuner(
            train_fn=train_fn,
            resources=resources,
            num_samples=tune_settings["num_samples"],
            max_concurrent_trials=tune_settings["max_concurrent_trials"],
            param_space={**search_space, "log_sys_usage": log_sys_usage},
        )

        result_grid = tuner.fit()

        self.results_df = self.cleanup_results_dataframe(result_grid.get_dataframe())
        global_avg_metrics = self.aggregate_system_metrics(result_grid, log_sys_usage)

        print(f"\n[{self.name}] Experiment completed!")
        print(f"[{self.name}] Results:")
        print(self.results_df)

        return {
            "results_df": self.results_df,
            "global_avg_metrics": global_avg_metrics
        }
