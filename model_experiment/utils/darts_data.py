from typing import Any, Dict

import pandas as pd
from darts import TimeSeries
from darts.dataprocessing.transformers import Scaler


def load_darts_target_covariates(
    data_path: str,
    *,
    date_column: str,
    freq: str,
    model_name: str,
    clip_value: float = 10.0,
    robust_scale: bool = True,
    use_covariates: bool = True,
    num_batches: int = 0,
    batch_size: int = 128,
    input_chunk_length: int = 96,
    output_chunk_length: int = 96,
) -> Dict[str, Any]:
    print(f"[{model_name}] Loading data from: {data_path}")
    df = pd.read_csv(data_path, parse_dates=[date_column])
    df.set_index(date_column, inplace=True)

    dup_count = df.index.duplicated().sum()
    if dup_count > 0:
        print(f"[{model_name}] Found {dup_count} duplicate timestamps, removing...")
        df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index().resample(freq).mean()

    if robust_scale:
        med = df.median(axis=0)
        mad = (df - med).abs().median(axis=0)
        mad = mad.replace(0.0, 1.0)
        df = ((df - med) / mad).clip(-clip_value, clip_value)

    target_col = df.columns[-1]
    target_series = TimeSeries.from_dataframe(
        df,
        value_cols=target_col,
        freq=freq,
        fill_missing_dates=True,
        fillna_value=0.0,
    )

    covariate_series = None
    covariate_cols = list(df.columns[:-1])
    if use_covariates and covariate_cols:
        covariate_series = TimeSeries.from_dataframe(
            df,
            value_cols=covariate_cols,
            freq=freq,
            fill_missing_dates=True,
            fillna_value=0.0,
        )
        print(
            f"[{model_name}] Target: {target_col} (last column), "
            f"Covariates: {len(covariate_cols)} features"
        )
    elif use_covariates:
        print(f"[{model_name}] Target: {target_col} (last column), No covariate columns found")
    else:
        print(f"[{model_name}] Target: {target_col} (last column), Covariates: disabled")

    target_scaled = Scaler().fit_transform(target_series)
    cov_scaled = None
    if covariate_series is not None:
        cov_scaled = Scaler().fit_transform(covariate_series)

    print(f"[{model_name}] Dataset shape: {df.shape}, Series length: {len(target_scaled)}")
    return {
        "target": target_scaled,
        "covariates": cov_scaled,
    }
