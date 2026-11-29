"""
Chronos-2 Ray Tune Experiment
Uses pipeline.fit() API from chronos-forecasting >= 2.2
Reference: chronos-2-quickstart.ipynb (Fine-Tuning section)
"""
from contextlib import contextmanager
import math
import os
from pathlib import Path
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
from utils.data_shm.cache_actor import DataCacheActor
from utils.data_shm.cache_key import make_shm_dataset_key
from utils.data_shm.chronos2_dataset import (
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

from transformers.trainer_callback import TrainerCallback


class _LastLossCallback(TrainerCallback):
    """Captures the last logged training loss from pipeline.fit()'s internal
    HF Trainer. fit() discards the Trainer (and its log_history) before
    returning, but already forwards a `callbacks` list straight into the
    Trainer constructor, so this reads the loss out without touching the
    chronos-forecasting package."""

    def __init__(self):
        self.last_loss = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        # HF Trainer logs per-step running loss under "loss" during training,
        # then a final summary under "train_loss" when train() completes.
        # A trial whose computed num_steps is smaller than logging_steps
        # (observed in a 1-trial smoke test: num_steps=1 < logging_steps=100)
        # never fires a per-step "loss" log at all -- only the final
        # "train_loss" summary -- so both keys must be checked.
        if not logs:
            return
        if "train_loss" in logs:
            self.last_loss = logs["train_loss"]
        elif "loss" in logs:
            self.last_loss = logs["loss"]


DISTRIBUTED_ENV_KEYS = (
    "MASTER_ADDR",
    "MASTER_PORT",
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
    "TORCHELASTIC_RUN_ID",
    "NODE_RANK",
    "SLURM_PROCID",
    "SLURM_LOCALID",
    "SLURM_NODEID",
    "SLURM_NTASKS",
    "SLURM_NTASKS_PER_NODE",
    "SLURM_JOB_NUM_NODES",
    "SLURM_NNODES",
    "SLURM_TASKS_PER_NODE",
    "PMI_RANK",
    "PMI_SIZE",
    "PMI_LOCAL_RANK",
    "PMI_LOCAL_SIZE",
    "OMPI_COMM_WORLD_RANK",
    "OMPI_COMM_WORLD_SIZE",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "OMPI_COMM_WORLD_LOCAL_SIZE",
    "MV2_COMM_WORLD_RANK",
    "MV2_COMM_WORLD_SIZE",
    "MV2_COMM_WORLD_LOCAL_RANK",
    "MV2_COMM_WORLD_LOCAL_SIZE",
)


@contextmanager
def _single_process_training_env():
    old_values = {key: os.environ.get(key) for key in DISTRIBUTED_ENV_KEYS}
    for key in DISTRIBUTED_ENV_KEYS:
        os.environ.pop(key, None)

    try:
        yield
    finally:
        for key, value in old_values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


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
        """Resolve model_id to an absolute local path or a Hugging Face hub ID."""
        model_path = Path(model_id).expanduser()
        if model_path.is_absolute():
            return str(model_path)

        project_root = Path(__file__).resolve().parent.parent
        candidates = [
            project_root / model_path,
            Path.cwd() / model_path,
            Path(__file__).resolve().parent / model_path,
        ]

        for candidate in candidates:
            if candidate.exists():
                return str(candidate.resolve())

        return model_id

    def _calculate_max_steps(self, num_samples, batch_size, num_epochs):
        """Calculate max_steps from a sampled-window budget, matching TimesFM."""
        steps_per_epoch = math.ceil(num_samples / batch_size)
        max_steps = steps_per_epoch * num_epochs

        print(f"[{self.name}] Epoch simulation:")
        print(f"  num_samples={num_samples}, batch_size={batch_size}, steps/epoch={steps_per_epoch}")
        print(f"  num_epochs={num_epochs} -> max_steps={max_steps}")

        return max_steps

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
            with _single_process_training_env():
                pipeline: Chronos2Pipeline = BaseChronosPipeline.from_pretrained(
                    model_id, device_map=device_map
                )

                total_params = sum(p.numel() for p in pipeline.model.parameters())
                collected_metrics["model_parameters"] = total_params
                collected_metrics["num_steps"] = num_steps
                collected_metrics["finetune_mode"] = finetune_mode

                tmpdir = tempfile.mkdtemp(prefix="chronos2_")
                loss_cb = _LastLossCallback()
                # pipeline.fit() forwards **extra_trainer_kwargs straight into
                # TrainingArguments, which otherwise defaults seed=42
                # regardless of this experiment's --seed (HF's Trainer calls
                # set_seed(args.seed) internally) -- passing it explicitly
                # makes baseline/SHM comparable for the same drawn config
                # instead of both silently landing on the same fixed 42.
                train_seed = config.get("train_seed")
                extra_fit_kwargs = {"seed": train_seed} if train_seed is not None else {}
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
                        callbacks=[loss_cb],
                        **extra_fit_kwargs,
                    )
                    collected_metrics["train_model_time_s"] = time.perf_counter() - train_start
                    if loss_cb.last_loss is not None:
                        collected_metrics["final_loss"] = float(loss_cb.last_loss)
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
            collected_metrics["error"] = str(exc)[:4000]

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
        # Create the shared (unsharded) actor here, in the driver: an actor first
        # created inside a trial is owned by that trial's worker and dies with it,
        # dropping the cache, so later trials would silently re-parse the CSV.
        self._get_or_create_cache_actor()
        def train_fn(config):
            warnings.filterwarnings("ignore", category=DeprecationWarning)

            restore_monitor = None
            if config.get("log_sys_usage", False):
                restore_monitor = patch_util_monitor()

            try:
                loader_kwargs = self._build_shm_loader_kwargs(data_path, config, **kwargs)
                dataset_key = self._build_shm_dataset_key(data_path, loader_kwargs)
                cache_actor = self._get_or_create_cache_actor(dataset_key)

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
