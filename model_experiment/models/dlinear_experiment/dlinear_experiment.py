import os
import warnings
from typing import Any, Dict

import pandas as pd
import torch

from darts import TimeSeries
from darts.models.forecasting.dlinear import DLinearModel as DartsDLinear
from darts.dataprocessing.transformers import Scaler

import ray
from ray import tune

from class_experiment import BaseRayTuneExperiment
from utils.patch_util_monitor import patch_util_monitor


class DLinearExperiment(BaseRayTuneExperiment):

    def __init__(self):
        super().__init__(name="DLinear")

    def load_data(self, data_path: str, **kwargs) -> Any:
        date_column = kwargs.get('date_column', self.model_config.get('date_column', 'date'))
        freq = kwargs.get('freq', self.model_config.get('freq', 'h'))
        clip_value = float(kwargs.get('clip_value', self.model_config.get('clip_value', 10.0)))
        robust_scale = bool(kwargs.get('robust_scale', self.model_config.get('robust_scale', True)))
        use_covariates = bool(kwargs.get('use_covariates', self.model_config.get('use_covariates', True)))

        print(f"[{self.name}] Loading data from: {data_path}")
        df = pd.read_csv(data_path, parse_dates=[date_column])
        df.set_index(date_column, inplace=True)

        # Remove duplicates
        dup_count = df.index.duplicated().sum()
        if dup_count > 0:
            print(f"[{self.name}] Found {dup_count} duplicate timestamps, removing...")
            df = df[~df.index.duplicated(keep="first")]
        df = df.sort_index()
        df = df.resample(freq).mean()

        if robust_scale:
            med = df.median(axis=0)
            mad = (df - med).abs().median(axis=0)
            mad = mad.replace(0.0, 1.0)
            df = (df - med) / mad
            df = df.clip(-clip_value, clip_value)
        num_batches = int(self.model_config.get('num_batches', 0))
        if num_batches > 0:
            bs = int(self.model_config.get('batch_size', 128))
            ic = int(self.model_config.get('input_chunk_length', 96))
            oc = int(self.model_config.get('output_chunk_length', 96))
            needed = (num_batches * bs) + ic + oc - 1
            if len(df) > needed:
                df = df.iloc[:needed]
                print(f"[{self.name}] Limited to {needed} rows ({num_batches} batches x {bs})")
        # Target = last column
        target_col = df.columns[-1]
        target_series = TimeSeries.from_dataframe(df, value_cols=target_col, freq=freq, fill_missing_dates=True, fillna_value=0.0)

        covariate_series = None
        if use_covariates:
            covariate_cols = list(df.columns[:-1])
            if covariate_cols:
                covariate_series = TimeSeries.from_dataframe(df, value_cols=covariate_cols, freq=freq, fill_missing_dates=True, fillna_value=0.0)
                print(f"[{self.name}] Target: {target_col} (last column), Covariates: {len(covariate_cols)} features")
            else:
                print(f"[{self.name}] Target: {target_col} (last column), No covariate columns found")
        else:
            print(f"[{self.name}] Target: {target_col} (last column), Covariates: disabled")

        # Scale
        target_scaler = Scaler()
        target_scaled = target_scaler.fit_transform(target_series)

        cov_scaled = None
        if covariate_series is not None:
            cov_scaler = Scaler()
            cov_scaled = cov_scaler.fit_transform(covariate_series)

        print(f"[{self.name}] Dataset shape: {df.shape}, Series length: {len(target_scaled)}")
        return {
            "target": target_scaled,
            "covariates": cov_scaled,
        }

    def create_train_function(self, data_path: str, **kwargs) -> callable:
        model_config = self.model_config

        def train_fn(config):
            torch.set_default_dtype(torch.float32)
            warnings.filterwarnings("ignore")

            restore_monitor = None
            if config.get("log_sys_usage", False):
                restore_monitor = patch_util_monitor()

            try:
                collected_metrics = {}

                try:
                    data = self.load_data(data_path, freq=config.get("freq", model_config.get("freq", "h")), **kwargs)
                    target_scaled = data["target"]
                    cov_scaled = data["covariates"]

                    train_target = target_scaled
                    train_cov = cov_scaled

                    input_chunk_length = config.get("input_chunk_length", model_config.get("input_chunk_length", 96))
                    output_chunk_length = config.get("output_chunk_length", model_config.get("output_chunk_length", 96))
                    shared_weights = config.get("shared_weights", model_config.get("shared_weights", False))

                    # Clip input_chunk_length if series is too short for the chosen freq
                    series_len = len(train_target)
                    max_input = series_len - output_chunk_length
                    if max_input < input_chunk_length:
                        input_chunk_length = max(1, max_input)
                        print(f"[{self.name}] Warning: clipped input_chunk_length to {input_chunk_length} (series_len={series_len})")
                    collected_metrics["actual_input_chunk_length"] = input_chunk_length

                    pl_trainer_kwargs = {
                        "accelerator": "auto",
                        "enable_progress_bar": False,
                        "enable_model_summary": False,
                        "logger": False,
                    }

                    model = DartsDLinear(
                        input_chunk_length=input_chunk_length,
                        output_chunk_length=output_chunk_length,
                        shared_weights=shared_weights,
                        kernel_size=config.get("kernel_size", model_config.get("kernel_size", 25)),
                        const_init=config.get("const_init", model_config.get("const_init", True)),
                        n_epochs=config.get("n_epochs", model_config.get("n_epochs", 4)),
                        batch_size=config.get("batch_size", model_config.get("batch_size", 128)),
                        optimizer_kwargs={"lr": config.get("lr", model_config.get("lr", 1e-3))},
                        random_state=config.get("random_state", model_config.get("random_state", 42)),
                        pl_trainer_kwargs=pl_trainer_kwargs,
                        force_reset=True,
                        save_checkpoints=False,
                    )

                    fit_kwargs = {"series": train_target}
                    if train_cov is not None and not shared_weights:
                        fit_kwargs["past_covariates"] = train_cov

                    model.fit(**fit_kwargs)

                    collected_metrics["model_parameters"] = sum(
                        p.numel() for p in model.model.parameters()
                    )
                    collected_metrics["epochs_trained"] = model.epochs_trained

                except Exception as exc:
                    collected_metrics["failed"] = 1
                    collected_metrics["error_type"] = type(exc).__name__
                    collected_metrics["error"] = str(exc)[:500]

                tune.report(collected_metrics)
            finally:
                if restore_monitor is not None:
                    restore_monitor()

        return train_fn

    def run_experiment(self, data_path: str, output_file: str = None, time_tracking: bool = False, log_sys_usage: bool = False, max_concurrent: int = None, num_trials: int = None, **kwargs) -> Dict[str, Any]:
        search_space = self.build_search_space()
        train_fn = self.create_train_function(data_path, **kwargs)

        tune_settings = self.get_tune_settings(max_concurrent=max_concurrent, num_trials=num_trials)

        self.init_ray()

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
