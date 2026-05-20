import importlib
import time
import warnings
from typing import Any, Dict, Tuple

import ray
import torch
from ray import tune

from class_experiment import BaseRayTuneExperiment
from data_cache_actor import DataCacheActor
from hashfuc import make_shm_dataset_key
from shm_gluonts_dataset import (
    RegularGluonTSDataset,
    ShmGluonTSDataset,
    load_csv_to_regular,
    load_csv_to_shm,
)
from utils.patch_util_monitor import patch_util_monitor


def _import_gluonts_components() -> Tuple[Any, Any]:
    try:
        dataset_module = importlib.import_module("gluonts.dataset.common")
        patchtst_module = importlib.import_module("gluonts.torch.model.patch_tst")
    except ImportError as e:
        raise ImportError(
            "GluonTS PatchTST dependencies are missing. "
            "Install with: pip install gluonts"
        ) from e

    return dataset_module.ListDataset, patchtst_module.PatchTSTEstimator


def _import_patchtst_estimator():
    try:
        mod = importlib.import_module("gluonts.torch.model.patch_tst")
    except ImportError as e:
        raise ImportError(
            "GluonTS PatchTST dependencies are missing. "
            "Install with: pip install gluonts"
        ) from e
    return mod.PatchTSTEstimator


class PatchTSTGluontsExperiment(BaseRayTuneExperiment):

    CACHE_ACTOR_NAME = "PatchTST_DataCache"

    def __init__(self):
        super().__init__(name="PatchTSTGluonts")
        self._dataset = None
        self._num_variates = None
        self._cache_actor = None

    def load_data(self, data_path: str, **kwargs) -> Any:
        print(f"[{self.name}] Loading data from: {data_path}")
        loader_kwargs = self._build_dataset_loader_kwargs({}, **kwargs)
        self._dataset = load_csv_to_regular(data_path, **loader_kwargs)
        self._num_variates = len(self._dataset)

        print(f"[{self.name}] Created GluonTS dataset with {self._num_variates} variates")
        return self._dataset

    def create_train_function(self, data_path: str, **kwargs) -> callable:
        model_config = self.model_config

        # Validate GluonTS imports in the driver process.
        _import_gluonts_components()

        def train_fn(config):
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)

            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("medium")

            restore_monitor = None
            if config.get("log_sys_usage", False):
                restore_monitor = patch_util_monitor()

            try:
                _, PatchTSTEstimator = _import_gluonts_components()
                load_start = time.perf_counter()
                dataset = self.load_data(
                    data_path,
                    freq=config.get("freq", model_config.get("freq", "min")),
                    **kwargs,
                )
                load_dataset_time_s = time.perf_counter() - load_start

                collected_metrics = {
                    "load_dataset_time_s": load_dataset_time_s,
                }

                precision = 32 if config.get("f32_precision", model_config.get("f32_precision", True)) else 16

                trainer_kwargs = dict(
                    max_epochs=config.get("max_epochs", model_config.get("max_epochs", 5)),
                    accelerator="auto",
                    devices="auto",
                    enable_progress_bar=False,
                    enable_model_summary=False,
                    logger=False,
                    gradient_clip_val=float(
                        config.get("gradient_clip_val", model_config.get("gradient_clip_val", 1.0))
                    ),
                    gradient_clip_algorithm=str(
                        config.get(
                            "gradient_clip_algorithm",
                            model_config.get("gradient_clip_algorithm", "norm"),
                        )
                    ),
                    precision=precision,
                )

                estimator = PatchTSTEstimator(
                    prediction_length=config.get(
                        "prediction_length",
                        model_config.get("prediction_length", 96),
                    ),
                    context_length=config.get("context_length", model_config.get("context_length", 192)),
                    patch_len=config.get("patch_len", model_config.get("patch_len", 16)),
                    scaling=config.get("scaling", model_config.get("scaling", "std")),
                    batch_size=config.get("batch_size", model_config.get("batch_size", 64)),
                    num_batches_per_epoch=config.get(
                        "num_batches_per_epoch",
                        model_config.get("num_batches_per_epoch", 100),
                    ),
                    lr=config.get("lr", model_config.get("lr", 1e-3)),
                    trainer_kwargs=trainer_kwargs,
                )

                try:
                    train_start = None
                    RegularGluonTSDataset.patch_estimator_transforms(estimator)
                    train_start = time.perf_counter()
                    predictor = estimator.train(
                        dataset,
                        cache_data=True,
                        shuffle_buffer_length=config.get(
                            "shuffle_buffer_length",
                            model_config.get("shuffle_buffer_length", 1024),
                        ),
                    )
                    collected_metrics["train_model_time_s"] = time.perf_counter() - train_start

                    prediction_net = getattr(predictor, "prediction_net", None)
                    if prediction_net is not None and hasattr(prediction_net, "parameters"):
                        collected_metrics["model_parameters"] = sum(
                            p.numel() for p in prediction_net.parameters()
                        )
                except Exception as exc:
                    if "train_model_time_s" not in collected_metrics and train_start is not None:
                        collected_metrics["train_model_time_s"] = time.perf_counter() - train_start
                    collected_metrics["failed"] = 1
                    collected_metrics["error_type"] = type(exc).__name__
                    collected_metrics["error"] = str(exc)[:500]

                tune.report(collected_metrics)
            finally:
                if restore_monitor is not None:
                    restore_monitor()

        return train_fn

    # ---- SHM mode helpers ----

    def _build_dataset_loader_kwargs(self, config: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        return {
            "date_column": kwargs.get("date_column", self.model_config.get("date_column", "date")),
            "freq": config.get("freq", kwargs.get("freq", self.model_config.get("freq", "h"))),
            "normalize": bool(kwargs.get("normalize", self.model_config.get("normalize", True))),
            "fill_nan": bool(kwargs.get("fill_nan", self.model_config.get("fill_nan", True))),
            "apply_resample": bool(
                kwargs.get("apply_resample", self.model_config.get("apply_resample", True))
            ),
        }

    def _get_or_create_cache_actor(self):
        actor = DataCacheActor.options(
            name=self.CACHE_ACTOR_NAME,
            get_if_exists=True,
        ).remote()
        self._cache_actor = actor
        return actor

    def _build_shm_loader_kwargs(self, config: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        return self._build_dataset_loader_kwargs(config, **kwargs)

    def _build_shm_dataset_key(self, data_path: str, loader_kwargs: Dict[str, Any]) -> str:
        return make_shm_dataset_key(
            data_path=data_path,
            freq=loader_kwargs["freq"],
            normalize=loader_kwargs["normalize"],
            fill_nan=loader_kwargs["fill_nan"],
            apply_resample=loader_kwargs["apply_resample"],
        )

    def create_train_function_shm(self, data_path: str, **kwargs) -> callable:
        model_config = self.model_config
        cache_actor = self._get_or_create_cache_actor()

        def train_fn(config):
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)

            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("medium")

            restore_monitor = None
            if config.get("log_sys_usage", False):
                restore_monitor = patch_util_monitor()

            try:
                PatchTSTEstimator = _import_patchtst_estimator()

                loader_kwargs = self._build_shm_loader_kwargs(config, **kwargs)
                dataset_key = self._build_shm_dataset_key(data_path, loader_kwargs)
                load_start = time.perf_counter()
                entry = ray.get(
                    cache_actor.get_or_load_shm.remote(
                        dataset_key,
                        data_path,
                        load_csv_to_shm,
                        loader_kwargs,
                    )
                )

                dataset = ShmGluonTSDataset(entry["shm_refs"])
                ray_put_time_s = float(entry.get("request_ray_put_time_s", 0.0))
                ray_get_time_s = float(getattr(dataset, "ray_get_time_s", 0.0))
                ray_overhead_time_s = ray_put_time_s + ray_get_time_s
                load_dataset_time_s = time.perf_counter() - load_start

                collected_metrics = {
                    "dataset_key": dataset_key,
                    "load_dataset_time_s": load_dataset_time_s,
                    "ray_put_time_s": ray_put_time_s,
                    "ray_get_time_s": ray_get_time_s,
                    "ray_overhead_time_s": ray_overhead_time_s,
                    "ray_cache_hit": int(bool(entry.get("cache_hit", False))),
                }

                precision = 32 if config.get("f32_precision", model_config.get("f32_precision", True)) else 16

                trainer_kwargs = dict(
                    max_epochs=config.get("max_epochs", model_config.get("max_epochs", 5)),
                    accelerator="auto",
                    devices="auto",
                    enable_progress_bar=False,
                    enable_model_summary=False,
                    logger=False,
                    gradient_clip_val=float(
                        config.get("gradient_clip_val", model_config.get("gradient_clip_val", 1.0))
                    ),
                    gradient_clip_algorithm=str(
                        config.get(
                            "gradient_clip_algorithm",
                            model_config.get("gradient_clip_algorithm", "norm"),
                        )
                    ),
                    precision=precision,
                )

                estimator = PatchTSTEstimator(
                    prediction_length=config.get(
                        "prediction_length",
                        model_config.get("prediction_length", 96),
                    ),
                    context_length=config.get("context_length", model_config.get("context_length", 192)),
                    patch_len=config.get("patch_len", model_config.get("patch_len", 16)),
                    scaling=config.get("scaling", model_config.get("scaling", "std")),
                    batch_size=config.get("batch_size", model_config.get("batch_size", 64)),
                    num_batches_per_epoch=config.get(
                        "num_batches_per_epoch",
                        model_config.get("num_batches_per_epoch", 100),
                    ),
                    lr=config.get("lr", model_config.get("lr", 1e-3)),
                    trainer_kwargs=trainer_kwargs,
                )

                try:
                    train_start = None
                    ShmGluonTSDataset.patch_estimator_transforms(estimator)
                    train_start = time.perf_counter()
                    predictor = estimator.train(
                        dataset,
                        cache_data=True,
                        shuffle_buffer_length=config.get(
                            "shuffle_buffer_length",
                            model_config.get("shuffle_buffer_length", 1024),
                        ),
                    )
                    collected_metrics["train_model_time_s"] = time.perf_counter() - train_start

                    prediction_net = getattr(predictor, "prediction_net", None)
                    if prediction_net is not None and hasattr(prediction_net, "parameters"):
                        collected_metrics["model_parameters"] = sum(
                            p.numel() for p in prediction_net.parameters()
                        )
                except Exception as exc:
                    if "train_model_time_s" not in collected_metrics and train_start is not None:
                        collected_metrics["train_model_time_s"] = time.perf_counter() - train_start
                    collected_metrics["failed"] = 1
                    collected_metrics["error_type"] = type(exc).__name__
                    collected_metrics["error"] = str(exc)[:500]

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
        tune_settings = self.get_tune_settings(max_concurrent=max_concurrent, num_trials=num_trials)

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
            "global_avg_metrics": global_avg_metrics,
        }
