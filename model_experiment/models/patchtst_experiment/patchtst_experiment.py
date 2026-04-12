import os
import warnings
from typing import Any, Dict

import pandas as pd
import torch

from transformers import (
    PatchTSTConfig,
    PatchTSTForPrediction,
    Trainer,
    TrainingArguments,
)
from tsfm_public.toolkit.dataset import ForecastDFDataset
from tsfm_public.toolkit.time_series_preprocessor import TimeSeriesPreprocessor

import ray
from ray import tune

from class_experiment import BaseRayTuneExperiment
from utils.patch_util_monitor import patch_util_monitor


class PatchTSTExperiment(BaseRayTuneExperiment):

    def __init__(self):
        super().__init__(name="PatchTST")

    def load_data(self, data_path: str, **kwargs) -> Any:
        date_column = kwargs.get('date_column', self.model_config.get('date_column', 'date'))

        print(f"[{self.name}] Loading data from: {data_path}")
        df = pd.read_csv(data_path, parse_dates=[date_column])

        # Remove duplicates
        dup_count = df[date_column].duplicated().sum()
        if dup_count > 0:
            print(f"[{self.name}] Found {dup_count} duplicate timestamps, removing...")
            df = df[~df[date_column].duplicated(keep="first")]
        df = df.sort_values(date_column).reset_index(drop=True)

        # Limit data if num_batches is set
        num_batches = int(self.model_config.get('num_batches', 0))
        if num_batches > 0:
            bs = int(self.model_config.get('batch_size', 64))
            cl = int(self.model_config.get('context_length', 96))
            pl = int(self.model_config.get('prediction_length', 96))
            needed = (num_batches * bs) + cl + pl - 1
            if len(df) > needed:
                df = df.iloc[:needed]
                print(f"[{self.name}] Limited to {needed} rows ({num_batches} batches x {bs})")

        # Forecast columns = all columns except date
        forecast_columns = [c for c in df.columns if c != date_column]
        num_channels = len(forecast_columns)

        # Scaling is handled by TimeSeriesPreprocessor (standard scaling)
        print(f"[{self.name}] Dataset shape: {df.shape}, Channels: {num_channels}")
        return {
            "df": df,
            "date_column": date_column,
            "forecast_columns": forecast_columns,
            "num_channels": num_channels,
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

                data = self.load_data(data_path, **kwargs)
                df = data["df"]
                date_column = data["date_column"]
                forecast_columns = data["forecast_columns"]
                num_channels = data["num_channels"]

                # Model params from config
                context_length = config.get("context_length", model_config.get("context_length", 512))
                prediction_length = config.get("prediction_length", model_config.get("prediction_length", 96))
                patch_length = config.get("patch_length", model_config.get("patch_length", 16))
                patch_stride = config.get("patch_stride", model_config.get("patch_stride", patch_length))
                d_model = config.get("d_model", model_config.get("d_model", 128))
                num_attention_heads = config.get("num_attention_heads", model_config.get("num_attention_heads", 16))
                num_hidden_layers = config.get("num_hidden_layers", model_config.get("num_hidden_layers", 3))
                ffn_dim = config.get("ffn_dim", model_config.get("ffn_dim", 256))
                dropout = config.get("dropout", model_config.get("dropout", 0.2))
                head_dropout = config.get("head_dropout", model_config.get("head_dropout", 0.2))
                scaling = config.get("scaling", model_config.get("scaling", "std"))
                norm_type = config.get("norm_type", model_config.get("norm_type", "batchnorm"))

                n_epochs = config.get("n_epochs", model_config.get("n_epochs", 4))
                batch_size = config.get("batch_size", model_config.get("batch_size", 64))
                lr = config.get("lr", model_config.get("lr", 1e-4))

                # Preprocessing with tsfm_public (standard scaling by tsfm)
                tsp = TimeSeriesPreprocessor(
                    timestamp_column=date_column,
                    id_columns=[],
                    target_columns=forecast_columns,
                    scaling=True,  # Let tsfm handle standard scaling
                    context_length=context_length,
                    prediction_length=prediction_length,
                )
                tsp = tsp.train(df)

                # Create dataset with ForecastDFDataset (100% training, no val split)
                train_dataset = ForecastDFDataset(
                    tsp.preprocess(df),
                    id_columns=[],
                    timestamp_column=date_column,
                    target_columns=forecast_columns,
                    context_length=context_length,
                    prediction_length=prediction_length,
                )

                print(f"[{self.name}] Training samples: {len(train_dataset)}")

                # PatchTST config
                patchtst_config = PatchTSTConfig(
                    num_input_channels=num_channels,
                    context_length=context_length,
                    patch_length=patch_length,
                    patch_stride=patch_stride,
                    prediction_length=prediction_length,
                    d_model=d_model,
                    num_attention_heads=num_attention_heads,
                    num_hidden_layers=num_hidden_layers,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                    head_dropout=head_dropout,
                    scaling=scaling,
                    norm_type=norm_type,
                    loss="mse",
                    channel_attention=False,
                    pre_norm=True,
                )

                model = PatchTSTForPrediction(patchtst_config)

                # Training args (epoch-based)
                # Use CUDA if available, otherwise CPU (MPS causes NaN with PatchTST)
                use_cpu = not torch.cuda.is_available()

                training_args = TrainingArguments(
                    output_dir=f"./patchtst_tmp_{os.getpid()}",
                    overwrite_output_dir=True,
                    num_train_epochs=n_epochs,
                    per_device_train_batch_size=batch_size,
                    learning_rate=lr,
                    do_eval=False,
                    logging_strategy="epoch",
                    save_strategy="no",
                    report_to="none",
                    disable_tqdm=True,
                    label_names=["future_values"],
                    dataloader_num_workers=0,
                    use_cpu=use_cpu,
                )

                try:
                    trainer = Trainer(
                        model=model,
                        args=training_args,
                        train_dataset=train_dataset,
                    )

                    trainer.train()

                    collected_metrics["model_parameters"] = sum(
                        p.numel() for p in model.parameters()
                    )
                    collected_metrics["epochs_trained"] = n_epochs
                    collected_metrics["train_loss"] = trainer.state.log_history[-1].get("train_loss", None)

                except Exception as exc:
                    collected_metrics["failed"] = 1
                    collected_metrics["error_type"] = type(exc).__name__
                    collected_metrics["error"] = str(exc)[:500]
                finally:
                    # Clean up temp output dir
                    import shutil
                    tmp_dir = f"./patchtst_tmp_{os.getpid()}"
                    if os.path.exists(tmp_dir):
                        shutil.rmtree(tmp_dir, ignore_errors=True)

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
