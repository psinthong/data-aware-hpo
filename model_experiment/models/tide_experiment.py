import warnings
from typing import Any

import torch

from darts.models.forecasting.tide_model import TiDEModel as DartsTiDE
from ray import tune

from class_experiment import BaseRayTuneExperiment
from utils.darts_data import load_darts_target_covariates
from utils.patch_util_monitor import patch_util_monitor


class TiDEExperiment(BaseRayTuneExperiment):

    def __init__(self):
        super().__init__(name="TiDE")

    def load_data(self, data_path: str, **kwargs) -> Any:
        date_column = kwargs.get('date_column', self.model_config.get('date_column', 'date'))
        freq = kwargs.get('freq', self.model_config.get('freq', 'h'))
        clip_value = float(kwargs.get('clip_value', self.model_config.get('clip_value', 10.0)))
        robust_scale = bool(kwargs.get('robust_scale', self.model_config.get('robust_scale', True)))
        use_covariates = bool(kwargs.get('use_covariates', self.model_config.get('use_covariates', True)))
        return load_darts_target_covariates(
            data_path,
            date_column=date_column,
            freq=freq,
            model_name=self.name,
            clip_value=clip_value,
            robust_scale=robust_scale,
            use_covariates=use_covariates,
        )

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

                    model = DartsTiDE(
                        input_chunk_length=input_chunk_length,
                        output_chunk_length=output_chunk_length,
                        num_encoder_layers=config.get("num_encoder_layers", model_config.get("num_encoder_layers", 2)),
                        num_decoder_layers=config.get("num_decoder_layers", model_config.get("num_decoder_layers", 2)),
                        decoder_output_dim=config.get("decoder_output_dim", model_config.get("decoder_output_dim", 32)),
                        hidden_size=config.get("hidden_size", model_config.get("hidden_size", 256)),
                        temporal_decoder_hidden=config.get("temporal_decoder_hidden", model_config.get("temporal_decoder_hidden", 32)),
                        use_layer_norm=config.get("use_layer_norm", model_config.get("use_layer_norm", False)),
                        dropout=config.get("dropout", model_config.get("dropout", 0.1)),
                        n_epochs=config.get("n_epochs", model_config.get("n_epochs", 4)),
                        batch_size=config.get("batch_size", model_config.get("batch_size", 128)),
                        optimizer_kwargs={"lr": config.get("lr", model_config.get("lr", 1e-3))},
                        random_state=config.get("random_state", model_config.get("random_state", 42)),
                        pl_trainer_kwargs=pl_trainer_kwargs,
                        force_reset=True,
                        save_checkpoints=False,
                    )

                    fit_kwargs = {"series": train_target}
                    if train_cov is not None:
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
