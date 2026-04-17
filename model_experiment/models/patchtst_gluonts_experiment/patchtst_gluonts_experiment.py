import importlib
import os
import warnings
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import ray
import torch
from ray import tune

from class_experiment import BaseRayTuneExperiment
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


class PatchTSTGluontsExperiment(BaseRayTuneExperiment):

    def __init__(self):
        super().__init__(name="PatchTSTGluonts")
        self._dataset = None
        self._num_variates = None

    def load_data(self, data_path: str, **kwargs) -> Any:
        ListDataset, _ = _import_gluonts_components()

        date_column = kwargs.get("date_column", self.model_config.get("date_column", "date"))
        freq = kwargs.get("freq", self.model_config.get("freq", "h"))
        clip_value = float(kwargs.get("clip_value", self.model_config.get("clip_value", 10.0)))
        robust_scale = bool(kwargs.get("robust_scale", self.model_config.get("robust_scale", True)))

        print(f"[{self.name}] Loading data from: {data_path}")
        df = pd.read_csv(data_path, parse_dates=[date_column])
        df.set_index(date_column, inplace=True)

        dup_count = df.index.duplicated().sum()
        if dup_count > 0:
            print(f"[{self.name}] Found {dup_count} duplicate timestamps, removing...")
            df = df[~df.index.duplicated(keep="first")]
        df = df.sort_index()

        if robust_scale:
            med = df.median(axis=0)
            mad = (df - med).abs().median(axis=0)
            mad = mad.replace(0.0, 1.0)
            df = (df - med) / mad
            df = df.clip(-clip_value, clip_value)

        self._num_variates = df.shape[1]
        data_list = []
        for i in range(self._num_variates):
            data_list.append(
                {
                    "start": df.index[0],
                    "target": df.iloc[:, i].values.astype(np.float32),
                    "feat_static_cat": [i],
                }
            )

        self._dataset = ListDataset(data_list, freq=freq)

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
                dataset = self.load_data(data_path, **kwargs)

                collected_metrics = {}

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
                    predictor = estimator.train(
                        dataset,
                        cache_data=True,
                        shuffle_buffer_length=config.get(
                            "shuffle_buffer_length",
                            model_config.get("shuffle_buffer_length", 1024),
                        ),
                    )

                    prediction_net = getattr(predictor, "prediction_net", None)
                    if prediction_net is not None and hasattr(prediction_net, "parameters"):
                        collected_metrics["model_parameters"] = sum(
                            p.numel() for p in prediction_net.parameters()
                        )
                except Exception as exc:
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
        **kwargs,
    ) -> Dict[str, Any]:
        search_space = self.build_search_space()
        train_fn = self.create_train_function(data_path, **kwargs)

        tune_settings = self.get_tune_settings(max_concurrent=max_concurrent)

        ray.shutdown()
        ray.init(
            address=f"{os.environ['HEAD_NODE']}:{os.environ['RAY_PORT']}",
            _node_ip_address=os.environ["HEAD_NODE"],
        )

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
