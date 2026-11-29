"""
TimesFM 2.5 Ray Tune Experiment with LoRA Fine-Tuning
=====================================================
Mirrors Google's official LoRA fine-tuning example at
    timesfm-forecasting/examples/finetuning/finetune_lora.py
(TimesFm2_5ModelForPrediction + peft LoraConfig(target_modules="all-linear")
+ hand-rolled AdamW/CosineAnnealingLR loop), while supporting both a regular
in-process dataset and a Ray-Plasma-backed shared-memory dataset cached
across trials by a DataCacheActor.
"""

import importlib
import os
from pathlib import Path
import time
import warnings
from typing import Any, Dict

import ray
import torch
from ray import tune

from class_experiment import BaseRayTuneExperiment
from utils.data_shm.cache_actor import DataCacheActor
from utils.data_shm.cache_key import make_shm_dataset_key
from utils.data_shm.timesfm_dataset import (
    ShmTimesFMDataset,
    load_csv_to_timesfm_regular,
    load_csv_to_timesfm_shm,
)
from utils.patch_util_monitor import patch_util_monitor
from utils.seeding import seed_everything


def _import_timesfm_model_class():
    try:
        mod = importlib.import_module("transformers")
    except ImportError as e:
        raise ImportError(
            "transformers is required for TimesFM. "
            "Install the TimesFM environment with requirements-timesfm.txt."
        ) from e
    cls = getattr(mod, "TimesFm2_5ModelForPrediction", None)
    if cls is None:
        raise ImportError(
            "transformers.TimesFm2_5ModelForPrediction not found — "
            "use the TimesFM environment with transformers==5.9.0"
        )
    return cls


def _import_peft():
    try:
        peft_mod = importlib.import_module("peft")
    except ImportError as e:
        raise ImportError(
            "peft is required for LoRA fine-tuning. Install with: pip install peft"
        ) from e
    return peft_mod.LoraConfig, peft_mod.get_peft_model


class TimesFMExperiment(BaseRayTuneExperiment):

    CACHE_ACTOR_NAME = "TimesFM_DataCache"

    def __init__(self):
        super().__init__(name="TimesFM")
        self._dataset = None
        self._cache_actor = None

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

    # ---- Data loading (regular path) ----

    def load_data(self, data_path: str, **kwargs) -> Any:
        print(f"[{self.name}] Loading data from: {data_path}")
        config = kwargs.pop("config", {})
        context_len = int(kwargs.pop(
            "context_len", self.model_config.get("context_len", 512)
        ))
        horizon_len = int(kwargs.pop(
            "horizon_len", self.model_config.get("horizon_len", 96)
        ))
        num_samples = int(kwargs.pop(
            "num_samples", self.model_config.get("num_samples", 5000)
        ))
        seed = int(kwargs.pop("seed", self.model_config.get("seed", 42)))
        loader_kwargs = self._build_dataset_loader_kwargs(config, **kwargs)
        self._dataset = load_csv_to_timesfm_regular(
            data_path,
            context_len=context_len,
            horizon_len=horizon_len,
            num_samples=num_samples,
            seed=seed,
            **loader_kwargs,
        )
        print(
            f"[{self.name}] Built RegularTimesFMDataset: "
            f"context_len={context_len}, horizon_len={horizon_len}, "
            f"num_samples={num_samples}"
        )
        return self._dataset

    def _num_steps(self, config: Dict[str, Any]):
        value = config.get("num_steps", self.model_config.get("num_steps"))
        return None if value is None else int(value)

    def _num_samples(self, config: Dict[str, Any]) -> int:
        """Training-window budget. With `num_steps` set, sized to exactly
        num_steps batches (trained for 1 epoch), so every trial runs the same
        number of optimizer steps whatever its tuned batch_size -- like the
        GluonTS models' fixed num_batches_per_epoch."""
        num_steps = self._num_steps(config)
        if num_steps is not None:
            return num_steps * int(config.get("batch_size", self.model_config.get("batch_size", 64)))
        return int(config.get("num_samples", self.model_config.get("num_samples", 5000)))

    # ---- SHM mode helpers ----

    def _build_dataset_loader_kwargs(self, config: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        return {
            "date_column": kwargs.get(
                "date_column", self.model_config.get("date_column", "date")
            ),
            "freq": config.get(
                "freq", kwargs.get("freq", self.model_config.get("freq", "h"))
            ),
            "normalize": bool(
                kwargs.get("normalize", self.model_config.get("normalize", False))
            ),
            "fill_nan": bool(
                kwargs.get("fill_nan", self.model_config.get("fill_nan", True))
            ),
            "apply_resample": bool(
                kwargs.get(
                    "apply_resample", self.model_config.get("apply_resample", True)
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

    # ---- Training closures ----

    def create_train_function(self, data_path: str, **kwargs) -> callable:
        model_config = self.model_config

        # Validate heavy imports in the driver process so missing deps
        # surface before Tune spawns trials.
        _import_timesfm_model_class()
        _import_peft()

        def train_fn(config):
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)

            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("medium")

            restore_monitor = None
            if config.get("log_sys_usage", False):
                restore_monitor = patch_util_monitor()

            try:
                context_len = int(
                    config.get("context_len", model_config.get("context_len", 512))
                )
                horizon_len = int(
                    config.get("horizon_len", model_config.get("horizon_len", 96))
                )
                num_samples_data = self._num_samples(config)
                seed = int(config.get("seed", model_config.get("seed", 42)))

                load_start = time.perf_counter()
                dataset = self.load_data(
                    data_path,
                    config=config,
                    context_len=context_len,
                    horizon_len=horizon_len,
                    num_samples=num_samples_data,
                    seed=seed,
                    **kwargs,
                )
                load_dataset_time_s = time.perf_counter() - load_start

                collected_metrics = {
                    "load_dataset_time_s": load_dataset_time_s,
                }

                self._train_loop(
                    dataset=dataset,
                    config=config,
                    model_config=model_config,
                    context_len=context_len,
                    horizon_len=horizon_len,
                    collected_metrics=collected_metrics,
                )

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
        model_config = self.model_config

        _import_timesfm_model_class()
        _import_peft()

        def train_fn(config):
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)

            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("medium")

            restore_monitor = None
            if config.get("log_sys_usage", False):
                restore_monitor = patch_util_monitor()

            try:
                context_len = int(
                    config.get("context_len", model_config.get("context_len", 512))
                )
                horizon_len = int(
                    config.get("horizon_len", model_config.get("horizon_len", 96))
                )
                num_samples_data = self._num_samples(config)
                seed = int(config.get("seed", model_config.get("seed", 42)))

                loader_kwargs = self._build_shm_loader_kwargs(config, **kwargs)
                dataset_key = self._build_shm_dataset_key(data_path, loader_kwargs)
                cache_actor = self._get_or_create_cache_actor(dataset_key)

                load_start = time.perf_counter()
                entry = ray.get(
                    cache_actor.get_or_load_shm.remote(
                        dataset_key,
                        data_path,
                        load_csv_to_timesfm_shm,
                        loader_kwargs,
                    )
                )

                dataset = ShmTimesFMDataset(
                    entry["shm_refs"],
                    context_len=context_len,
                    horizon_len=horizon_len,
                    num_samples=num_samples_data,
                    seed=seed,
                )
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

                self._train_loop(
                    dataset=dataset,
                    config=config,
                    model_config=model_config,
                    context_len=context_len,
                    horizon_len=horizon_len,
                    collected_metrics=collected_metrics,
                )

                tune.report(collected_metrics)
            finally:
                if restore_monitor is not None:
                    restore_monitor()

        return train_fn

    # ---- Inner training loop, shared by regular and SHM paths ----

    def _train_loop(
        self,
        *,
        dataset,
        config: Dict[str, Any],
        model_config: Dict[str, Any],
        context_len: int,
        horizon_len: int,
        collected_metrics: Dict[str, Any],
    ) -> None:
        TimesFmModel = _import_timesfm_model_class()
        LoraConfig, get_peft_model = _import_peft()

        model_id = config.get(
            "model_id",
            model_config.get("model_id", "google/timesfm-2.5-200m-transformers"),
        )
        model_id = self._resolve_model_path(model_id)
        batch_size = int(config.get("batch_size", model_config.get("batch_size", 64)))
        num_epochs = (
            1 if self._num_steps(config) is not None
            else int(config.get("num_epochs", model_config.get("num_epochs", 3)))
        )
        lr = float(config.get("lr", model_config.get("lr", 1e-4)))
        lora_r = int(config.get("lora_r", model_config.get("lora_r", 4)))
        lora_alpha = int(
            config.get("lora_alpha", model_config.get("lora_alpha", 8))
        )
        lora_dropout = float(
            config.get("lora_dropout", model_config.get("lora_dropout", 0.05))
        )
        target_modules = config.get(
            "target_modules", model_config.get("target_modules", "all-linear")
        )

        # Before LoRA adapter init and DataLoader construction (both consume
        # RNG state) so the same drawn config is comparable between arms
        # instead of diverging on unrelated random weight init/shuffle order.
        seed_everything(config.get("train_seed"))

        device = "cuda" if torch.cuda.is_available() else "cpu"

        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

        try:
            train_start = None
            model = TimesFmModel.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map=device,
            )
            total_params = sum(p.numel() for p in model.parameters())

            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                lora_dropout=lora_dropout,
                bias="none",
            )
            model = get_peft_model(model, lora_cfg)
            trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            collected_metrics["model_parameters"] = total_params
            collected_metrics["trainable_parameters"] = trainable_params

            optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, weight_decay=0.01
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, num_epochs * len(loader))
            )

            train_start = time.perf_counter()
            model.train()
            last_loss = None
            for _ in range(num_epochs):
                for ctx, fut in loader:
                    ctx = ctx.to(device, dtype=torch.float32, non_blocking=True)
                    fut = fut.to(device, dtype=torch.float32, non_blocking=True)
                    outputs = model(
                        past_values=ctx,
                        future_values=fut,
                        forecast_context_len=context_len,
                    )
                    loss = outputs.loss
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=1.0
                    )
                    optimizer.step()
                    scheduler.step()
                    last_loss = float(loss.detach().cpu())

            collected_metrics["train_model_time_s"] = time.perf_counter() - train_start
            if last_loss is not None:
                collected_metrics["final_loss"] = last_loss
        except Exception as exc:
            if "train_model_time_s" not in collected_metrics and train_start is not None:
                collected_metrics["train_model_time_s"] = time.perf_counter() - train_start
            collected_metrics["failed"] = 1
            collected_metrics["error_type"] = type(exc).__name__
            collected_metrics["error"] = str(exc)[:500]
