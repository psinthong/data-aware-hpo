"""
Chronos-2 Ray Tune Experiment
Uses pipeline.fit() API from chronos-forecasting >= 2.2
Reference: chronos-2-quickstart.ipynb (Fine-Tuning section)
"""
import math
import os
import tempfile
import shutil
from typing import Any, Dict

import pandas as pd
import numpy as np

import ray
from ray import tune

from class_experiment import BaseRayTuneExperiment
from utils.patch_util_monitor import patch_util_monitor

try:
    from chronos import BaseChronosPipeline, Chronos2Pipeline
except ImportError as e:
    raise ImportError(
        "Chronos-2 dependencies are missing. Install with: "
        "pip install 'chronos-forecasting>=2.2'"
    ) from e


class Chronos2Experiment(BaseRayTuneExperiment):

    def __init__(self):
        super().__init__(name="Chronos2")

    def load_data(self, data_path: str, **kwargs) -> Any:
        """Load data and prepare train_inputs for pipeline.fit()."""
        date_column = kwargs.get('date_column', self.model_config.get('date_column', 'date'))
        target_column = kwargs.get('target_column', self.model_config.get('target_column', None))

        print(f"[{self.name}] Loading data from: {data_path}")
        df = pd.read_csv(data_path, parse_dates=[date_column])
        df.set_index(date_column, inplace=True)

        # Target = specified column or last column
        if target_column is None or target_column not in df.columns:
            target_column = df.columns[-1]

        # Covariate columns = all except target
        covariate_cols = [c for c in df.columns if c != target_column]

        print(f"[{self.name}] Target: {target_column}, Covariates: {len(covariate_cols)} columns")
        print(f"[{self.name}] Shape: {df.shape}")

        # Chronos-2 pipeline.fit() expects:
        # inputs = list of dicts with "target", "past_covariates", "future_covariates"
        # For traffic dataset: treat entire df as 1 time series with covariates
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

    def _calculate_max_steps(self, total_rows, context_length, prediction_length, batch_size, num_epochs):
        """Calculate max_steps to simulate epoch-based training with sliding windows.

        Uses the same formula as TimesFM/Darts:
        num_windows = total_rows - context_length - prediction_length + 1
        steps_per_epoch = ceil(num_windows / batch_size)
        max_steps = steps_per_epoch * num_epochs
        """
        num_windows = total_rows - context_length - prediction_length + 1
        steps_per_epoch = math.ceil(num_windows / batch_size)
        max_steps = steps_per_epoch * num_epochs

        print(f"[{self.name}] Epoch simulation:")
        print(f"  total_rows={total_rows}, context={context_length}, pred={prediction_length}")
        print(f"  num_windows={num_windows}, steps/epoch={steps_per_epoch}")
        print(f"  num_epochs={num_epochs} -> max_steps={max_steps}")

        return max_steps

    def create_train_function(self, data_path: str, **kwargs) -> callable:
        model_config = self.model_config

        def train_fn(config):
            import torch

            restore_monitor = None
            if config.get("log_sys_usage", False):
                restore_monitor = patch_util_monitor()

            collected_metrics = {}

            try:
                # Load data
                train_inputs = self.load_data(data_path, **kwargs)

                # Model config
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

                # Calculate num_steps from num_epochs (simulate epoch-based training)
                if num_epochs is not None:
                    total_rows = len(train_inputs[0]["target"])
                    ctx_len = context_length if context_length else 2048  # Chronos-2 default
                    num_steps = self._calculate_max_steps(
                        total_rows, ctx_len, prediction_length, batch_size, num_epochs
                    )

                # Resolve model path (local folder or HuggingFace hub)
                model_id = self._resolve_model_path(model_id)

                # Device: CUDA if available, else CPU
                device_map = "cuda" if torch.cuda.is_available() else "cpu"

                print(f"[{self.name}] Loading model: {model_id} on {device_map}")
                print(f"[{self.name}] Training: {num_steps} steps, batch_size={batch_size}, "
                      f"lr={lr}, mode={finetune_mode}")

                try:
                    # Load pipeline
                    pipeline: Chronos2Pipeline = BaseChronosPipeline.from_pretrained(
                        model_id, device_map=device_map
                    )

                    # Count parameters before fine-tuning
                    total_params = sum(p.numel() for p in pipeline.model.parameters())

                    # Fine-tune using pipeline.fit() with temp dir to avoid saving large checkpoint
                    tmpdir = tempfile.mkdtemp(prefix="chronos2_")
                    try:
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
                    finally:
                        shutil.rmtree(tmpdir, ignore_errors=True)

                    # Collect metrics
                    collected_metrics["model_parameters"] = total_params
                    collected_metrics["num_steps"] = num_steps
                    collected_metrics["finetune_mode"] = finetune_mode

                    if finetune_mode == "lora":
                        trainable_params = sum(
                            p.numel() for p in finetuned_pipeline.model.parameters() if p.requires_grad
                        )
                        collected_metrics["trainable_parameters"] = trainable_params

                except Exception as exc:
                    collected_metrics["failed"] = 1
                    collected_metrics["error_type"] = type(exc).__name__
                    collected_metrics["error"] = str(exc)[:500]

                tune.report(collected_metrics)
            finally:
                if restore_monitor is not None:
                    restore_monitor()

        return train_fn

    def run_experiment(self, data_path: str, output_file: str = None, time_tracking: bool = False, log_sys_usage: bool = False, max_concurrent: int = None, **kwargs) -> Dict[str, Any]:
        search_space = self.build_search_space()
        train_fn = self.create_train_function(data_path, **kwargs)

        tune_settings = self.get_tune_settings(max_concurrent=max_concurrent)

        ray.shutdown()
        ray.init(
            address=f"{os.environ['HEAD_NODE']}:{os.environ['RAY_PORT']}",
            _node_ip_address=os.environ['HEAD_NODE']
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
            "global_avg_metrics": global_avg_metrics
        }
