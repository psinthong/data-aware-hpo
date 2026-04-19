import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def generate_traffic_without_input(
    n_rows,
    num_series,
    output_file=None,
    freq="h",
    seed=42,
    noise_scale=5.0,
    chunk_rows=10000,
):
    """
    Generate synthetic traffic data from scratch (no input dataset required).

    Parameters
    ----------
    n_rows : int
        Total number of rows to generate.
    num_series : int
        Number of traffic series columns besides 'date' (including final 'OT').
    output_file : str, optional
        Path to save generated CSV.
    freq : str
        Frequency: 'min' for minute, 'h' for hour, 'd' for day.
    seed : int
        Random seed for reproducibility.
    noise_scale : float
        Standard deviation for additive noise.
    chunk_rows : int
        Rows per chunk when writing/processing to avoid high memory use.

    Returns
    -------
    DataFrame or None
        Returns DataFrame only when output_file is None.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be > 0")
    if num_series <= 0:
        raise ValueError("num_series must be > 0")
    if noise_scale < 0:
        raise ValueError("noise_scale must be >= 0")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be > 0")

    freq_map = {
        "min": timedelta(minutes=1),
        "h": timedelta(hours=1),
        "d": timedelta(days=1),
    }
    if freq not in freq_map:
        print(f"Warning: Unknown frequency '{freq}', using 'h' (hourly)")
        freq = "h"

    print("Generating synthetic traffic data...")
    print(f"rows: {n_rows}")
    print(f"num_series: {num_series}")
    print(f"seed: {seed}")

    rng = np.random.default_rng(seed)

    minute_per_step = {"min": 1, "h": 60, "d": 1440}[freq]
    day_period = max(1, int((24 * 60) / minute_per_step))
    week_period = max(1, day_period * 7)

    base_level = rng.uniform(50.0, 250.0, size=(1, num_series)).astype(np.float32)
    daily_amp = rng.uniform(5.0, 40.0, size=(1, num_series)).astype(np.float32)
    weekly_amp = rng.uniform(2.0, 20.0, size=(1, num_series)).astype(np.float32)
    trend = rng.uniform(-0.002, 0.004, size=(1, num_series)).astype(np.float32)
    phase_daily = rng.uniform(0.0, 2.0 * np.pi, size=(1, num_series)).astype(np.float32)
    phase_weekly = rng.uniform(0.0, 2.0 * np.pi, size=(1, num_series)).astype(np.float32)

    def build_values_for_range(start_idx: int, end_idx: int) -> np.ndarray:
        t = np.arange(start_idx, end_idx, dtype=np.float32)[:, None]
        values = (
            base_level
            + daily_amp * np.sin((2.0 * np.pi * t / day_period) + phase_daily)
            + weekly_amp * np.sin((2.0 * np.pi * t / week_period) + phase_weekly)
            + (trend * t)
        )
        values += rng.normal(0.0, noise_scale, size=values.shape).astype(np.float32)
        return np.clip(values, a_min=0.0, a_max=None)

    # Keep traffic-like column pattern: date,0,1,2,...,OT
    if num_series == 1:
        sensor_cols = ["OT"]
    else:
        sensor_cols = [str(idx) for idx in range(num_series - 1)] + ["OT"]
    time_step = freq_map[freq]
    start_time = pd.Timestamp("2016-07-01 00:00:00")
    current_time = start_time

    if freq == "min":
        total_time = f"{n_rows / 60 / 24:.1f} days"
    elif freq == "h":
        total_time = f"{n_rows / 24 / 365:.1f} years"
    else:
        total_time = f"{n_rows / 365:.1f} years"

    print(f"Total rows to generate: {n_rows}")
    print(f"Chunk rows: {chunk_rows}")
    print(f"Frequency: {freq} ({time_step})")
    print(f"Total time covered: {total_time}")
    print(f"Starting timestamp: {current_time}")

    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n[Streaming Mode] Writing directly to: {output_path}")

        first_write = True
        generated_rows = 0
        chunk_idx = 0

        while generated_rows < n_rows:
            current_chunk_rows = min(chunk_rows, n_rows - generated_rows)
            end_row = generated_rows + current_chunk_rows
            chunk_idx += 1

            if chunk_idx % 20 == 0 or end_row == n_rows or chunk_idx == 1:
                print(
                    f"Creating chunk {chunk_idx}... "
                    f"(rows: {generated_rows} to {end_row}, timestamp: {current_time})"
                )

            chunk_values = build_values_for_range(generated_rows, end_row)
            timestamps = pd.date_range(start=current_time, periods=current_chunk_rows, freq=freq)
            current_time = timestamps[-1] + time_step

            df_chunk = pd.DataFrame(chunk_values, columns=sensor_cols)
            df_chunk.insert(0, "date", timestamps)

            if first_write:
                df_chunk.to_csv(output_path, index=False, header=True, mode="w")
                first_write = False
            else:
                df_chunk.to_csv(output_path, index=False, header=False, mode="a")

            generated_rows = end_row

        print("\nSynthetic data saved successfully!")
        print(f"Final timestamp: {current_time - time_step}")
        return None

    print("\n[In-Memory Mode] Storing all data in memory...")
    chunks = []
    generated_rows = 0
    chunk_idx = 0
    while generated_rows < n_rows:
        current_chunk_rows = min(chunk_rows, n_rows - generated_rows)
        end_row = generated_rows + current_chunk_rows
        chunk_idx += 1
        print(f"Creating chunk {chunk_idx}... (rows: {generated_rows} to {end_row})")

        chunk_values = build_values_for_range(generated_rows, end_row)
        timestamps = pd.date_range(start=current_time, periods=current_chunk_rows, freq=freq)
        current_time = timestamps[-1] + time_step

        df_chunk = pd.DataFrame(chunk_values, columns=sensor_cols)
        df_chunk.insert(0, "date", timestamps)
        chunks.append(df_chunk)
        generated_rows = end_row

    print("\nConcatenating all repeated data...")
    df_synthetic = pd.concat(chunks, ignore_index=True)

    print("\nSynthetic data generated successfully!")
    print(f"Final shape: {df_synthetic.shape}")
    print(f"Date range: {df_synthetic['date'].iloc[0]} to {df_synthetic['date'].iloc[-1]}")

    print("\nFirst few rows:")
    print(df_synthetic.head(3))
    print("\nLast few rows:")
    print(df_synthetic.tail(3))

    return df_synthetic


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic traffic data from total rows and series without input dataset"
    )
    parser.add_argument(
        "--rows",
        type=int,
        required=True,
        help="Total number of rows to generate",
    )
    parser.add_argument(
        "--series",
        "--num-series",
        dest="num_series",
        type=int,
        default=862,
        help="Number of data columns excluding date (includes final OT column)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="dataset/traffic/synthetic_traffic_generated.csv",
        help="Path to save synthetic data",
    )
    parser.add_argument(
        "--freq",
        "-f",
        type=str,
        default="h",
        choices=["min", "h", "d"],
        help="Frequency: 'min' (minute), 'h' (hour), 'd' (day)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=5.0,
        help="Noise level for synthetic values",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=10000,
        help="Rows per chunk for streaming/in-memory generation",
    )

    args = parser.parse_args()

    generate_traffic_without_input(
        n_rows=args.rows,
        num_series=args.num_series,
        output_file=args.output,
        freq=args.freq,
        seed=args.seed,
        noise_scale=args.noise_scale,
        chunk_rows=args.chunk_rows,
    )


if __name__ == "__main__":
    main()