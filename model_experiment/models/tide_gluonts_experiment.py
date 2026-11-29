import importlib
import os
import time
import warnings
from typing import Any, Dict

import ray
from ray import tune

from class_experiment import BaseRayTuneExperiment
from utils.data_shm.cache_actor import DataCacheActor
from utils.data_shm.cache_key import make_shm_dataset_key
from utils.data_shm.gluonts_dataset import (
    RegularGluonTSDataset,
    ShmGluonTSDataset,
    load_csv_to_regular,
    load_csv_to_shm,
    put_time_features,
)
from utils.patch_util_monitor import patch_util_monitor


def _import_tide_estimator():
    try:
        module = importlib.import_module("gluonts.torch.model.tide")
    except ImportError as exc:
        raise ImportError(
            "GluonTS TiDE dependencies are missing. Install with: pip install gluonts"
        ) from exc
    return module.TiDEEstimator


def _prepare_tide_runtime() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    import torch

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("medium")


class TiDEGluontsExperiment(BaseRayTuneExperiment):
    CACHE_ACTOR_NAME = "TiDE_DataCache"

    def __init__(self):
        super().__init__(name="TiDEGluonts")
        self._dataset = None
        self._num_variates = None
        self._cache_actor = None

    def cfg(self, config: Dict[str, Any], key: str, default: Any) -> Any:
        return config.get(key, self.model_config.get(key, default))

    def load_data(self, data_path: str, **kwargs) -> Any:
        print(f"[{self.name}] Loading data from: {data_path}")
        config = kwargs.pop("config", {})
        loader_kwargs = self._build_dataset_loader_kwargs(config, **kwargs)
        self._dataset = load_csv_to_regular(data_path, **loader_kwargs)
        self._num_variates = len(self._dataset)
        print(f"[{self.name}] Created GluonTS dataset with {self._num_variates} variates")
        return self._dataset

    def _build_dataset_loader_kwargs(
        self,
        config: Dict[str, Any],
        **kwargs,
    ) -> Dict[str, Any]:
        return {
            "date_column": kwargs.get(
                "date_column",
                self.model_config.get("date_column", "date"),
            ),
            "freq": config.get(
                "freq",
                kwargs.get("freq", self.model_config.get("freq", "h")),
            ),
            "normalize": bool(
                kwargs.get("normalize", self.model_config.get("normalize", True))
            ),
            "fill_nan": bool(
                kwargs.get("fill_nan", self.model_config.get("fill_nan", True))
            ),
            "apply_resample": bool(
                kwargs.get(
                    "apply_resample",
                    self.model_config.get("apply_resample", True),
                )
            ),
        }

    def _get_or_create_cache_actor(self, shard_key=None):
        # DATA_CACHE_SHARD_BY_KEY (opt-in, main_study only): one actor per
        # distinct key instead of one shared actor, so concurrent requests
        # queue behind N actors instead of 1.
        name = self.CACHE_ACTOR_NAME
        if shard_key and os.environ.get("DATA_CACHE_SHARD_BY_KEY"):
            name = f"{name}_{shard_key}"
        actor = DataCacheActor.options(
            name=name,
            get_if_exists=True,
            # Without this, an actor created from inside a trial (as this one
            # now is, for sharding) inherits the trial's own placement group
            # -- which only reserves GPU -- and creation fails with "cannot
            # fit into any bundles" since the actor also needs a CPU.
            scheduling_strategy="DEFAULT",
        ).remote()
        self._cache_actor = actor
        return actor

    def _build_shm_dataset_key(self, data_path: str, loader_kwargs: Dict[str, Any]) -> str:
        return make_shm_dataset_key(
            data_path=data_path,
            freq=loader_kwargs["freq"],
            normalize=loader_kwargs["normalize"],
            fill_nan=loader_kwargs["fill_nan"],
            apply_resample=loader_kwargs["apply_resample"],
            date_column=loader_kwargs["date_column"],
        )

    def _get_shared_time_features(self, cache_actor, dataset_key: str, estimator, refs):
        """TiDE's (num_features, T) time-feature array, built once per cached dataset.

        All series share one start and length, so one array serves every
        series and every trial (see SharedTimeFeatures). Cached in the
        dataset's own slot via get_or_attach. Returns ((array, start), cache_hit).
        """
        from gluonts.transform import AddTimeFeatures

        atf = next(
            t for t in estimator.create_transformation().transformations
            if isinstance(t, AddTimeFeatures)
        )
        names = ",".join(f.__name__ for f in atf.date_features)
        reply = ray.get(
            cache_actor.get_or_attach.remote(
                dataset_key,
                f"tide_time_features[{names}]",
                put_time_features,
                {"add_time_features": atf, "start": refs.starts[0], "n_timesteps": refs.n_timesteps},
            )
        )
        return (ray.get(reply["value"]), refs.starts[0]), reply["cache_hit"]

    def _build_trainer_kwargs(self, config: Dict[str, Any]) -> Dict[str, Any]:
        precision = 32 if self.cfg(config, "f32_precision", True) else 16
        return {
            "max_epochs": self.cfg(config, "max_epochs", 5),
            "accelerator": "auto",
            "devices": "auto",
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "logger": False,
            "precision": precision,
        }

    def _build_estimator_kwargs(
        self,
        config: Dict[str, Any],
        trainer_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "freq": self.cfg(config, "freq", "h"),
            "prediction_length": self.cfg(config, "prediction_length", 96),
            "context_length": self.cfg(config, "context_length", 192),
            "batch_size": self.cfg(config, "batch_size", 64),
            "num_batches_per_epoch": self.cfg(
                config,
                "num_batches_per_epoch",
                100,
            ),
            "lr": self.cfg(config, "lr", 1e-3),
            "trainer_kwargs": trainer_kwargs,
        }

    def _add_model_parameter_metrics(self, metrics: Dict[str, Any], predictor: Any) -> None:
        prediction_net = getattr(predictor, "prediction_net", None)
        if prediction_net is not None and hasattr(prediction_net, "parameters"):
            metrics["model_parameters"] = sum(
                p.numel() for p in prediction_net.parameters()
            )

    def _add_final_loss_metric(self, metrics: Dict[str, Any], train_output: Any) -> None:
        # train_model()'s PL ModelCheckpoint callback already monitors
        # "train_loss" (gluonts/torch/model/estimator.py) and tracks its best
        # value across training -- just reading it out, not computing anything new.
        ckpt_cb = getattr(train_output.trainer, "checkpoint_callback", None)
        score = getattr(ckpt_cb, "best_model_score", None) if ckpt_cb else None
        if score is not None:
            metrics["final_loss"] = float(score)

    def create_train_function(self, data_path: str, **kwargs) -> callable:
        _import_tide_estimator()
        model_config = self.model_config

        def train_fn(config):
            _prepare_tide_runtime()

            restore_monitor = None
            if config.get("log_sys_usage", False):
                restore_monitor = patch_util_monitor()

            try:
                TiDEEstimator = _import_tide_estimator()

                load_start = time.perf_counter()
                dataset = self.load_data(
                    data_path,
                    config=config,
                    freq=self.cfg(config, "freq", "min"),
                    **kwargs,
                )
                collected_metrics = {
                    "load_dataset_time_s": time.perf_counter() - load_start,
                }

                estimator = TiDEEstimator(
                    **self._build_estimator_kwargs(
                        config,
                        self._build_trainer_kwargs(config),
                    )
                )

                train_start = None
                try:
                    RegularGluonTSDataset.patch_estimator_transforms(estimator)
                    train_seed = config.get("train_seed")
                    if train_seed is not None:
                        import pytorch_lightning as pl
                        pl.seed_everything(train_seed, workers=True)
                    train_start = time.perf_counter()
                    train_output = estimator.train_model(
                        dataset,
                        cache_data=True,
                        shuffle_buffer_length=config.get(
                            "shuffle_buffer_length",
                            model_config.get("shuffle_buffer_length", 1024),
                        ),
                    )
                    predictor = train_output.predictor
                    collected_metrics["train_model_time_s"] = (
                        time.perf_counter() - train_start
                    )
                    self._add_model_parameter_metrics(collected_metrics, predictor)
                    self._add_final_loss_metric(collected_metrics, train_output)
                except Exception as exc:
                    if train_start is not None:
                        collected_metrics["train_model_time_s"] = (
                            time.perf_counter() - train_start
                        )
                    collected_metrics["failed"] = 1
                    collected_metrics["error_type"] = type(exc).__name__
                    collected_metrics["error"] = str(exc)[:500]

                tune.report(collected_metrics)
            finally:
                if restore_monitor is not None:
                    restore_monitor()

        return train_fn

    def create_train_function_shm(self, data_path: str, **kwargs) -> callable:
        # Create the shared (unsharded) actor here, in the driver: an actor first
        # created inside a trial is owned by that trial's worker and dies with it,
        # dropping the cache, so later trials would silently re-parse the CSV.
        self._get_or_create_cache_actor()
        _import_tide_estimator()
        model_config = self.model_config

        def train_fn(config):
            _prepare_tide_runtime()

            restore_monitor = None
            if config.get("log_sys_usage", False):
                restore_monitor = patch_util_monitor()

            try:
                TiDEEstimator = _import_tide_estimator()

                loader_kwargs = self._build_dataset_loader_kwargs(config, **kwargs)
                dataset_key = self._build_shm_dataset_key(data_path, loader_kwargs)
                cache_actor = self._get_or_create_cache_actor(dataset_key)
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
                collected_metrics = {
                    "dataset_key": dataset_key,
                    "load_dataset_time_s": time.perf_counter() - load_start,
                    "ray_put_time_s": ray_put_time_s,
                    "ray_get_time_s": ray_get_time_s,
                    "ray_overhead_time_s": ray_put_time_s + ray_get_time_s,
                    "ray_cache_hit": int(bool(entry.get("cache_hit", False))),
                }

                estimator = TiDEEstimator(
                    **self._build_estimator_kwargs(
                        config,
                        self._build_trainer_kwargs(config),
                    )
                )

                train_start = None
                try:
                    # Part of data prep, so it counts toward load time.
                    feat_start = time.perf_counter()
                    shared_time_features, feat_hit = self._get_shared_time_features(
                        cache_actor, dataset_key, estimator, entry["shm_refs"]
                    )
                    collected_metrics["load_dataset_time_s"] += time.perf_counter() - feat_start
                    collected_metrics["time_features_cache_hit"] = int(bool(feat_hit))
                    ShmGluonTSDataset.patch_estimator_transforms(
                        estimator, shared_time_features=shared_time_features
                    )
                    train_seed = config.get("train_seed")
                    if train_seed is not None:
                        import pytorch_lightning as pl
                        pl.seed_everything(train_seed, workers=True)
                    train_start = time.perf_counter()
                    train_output = estimator.train_model(
                        dataset,
                        cache_data=True,
                        shuffle_buffer_length=config.get(
                            "shuffle_buffer_length",
                            model_config.get("shuffle_buffer_length", 1024),
                        ),
                    )
                    predictor = train_output.predictor
                    collected_metrics["train_model_time_s"] = (
                        time.perf_counter() - train_start
                    )
                    self._add_model_parameter_metrics(collected_metrics, predictor)
                    self._add_final_loss_metric(collected_metrics, train_output)
                except Exception as exc:
                    if train_start is not None:
                        collected_metrics["train_model_time_s"] = (
                            time.perf_counter() - train_start
                        )
                    collected_metrics["failed"] = 1
                    collected_metrics["error_type"] = type(exc).__name__
                    collected_metrics["error"] = str(exc)[:500]

                tune.report(collected_metrics)
            finally:
                if restore_monitor is not None:
                    restore_monitor()

        return train_fn
