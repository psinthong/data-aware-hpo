import argparse
import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd


TIMESTAMP_EXAMPLE = "2016-07-01 00:00:00"
VALUE_EXAMPLE = "0.000000"
DEFAULT_COLUMNS_SIZE_ONLY = 50


def build_column_names(num_series: int) -> list[str]:
    if num_series == 1:
        return ["OT"]
    return [str(idx) for idx in range(num_series - 1)] + ["OT"]


def estimate_header_bytes(num_series: int) -> int:
    header = ",".join(["date", *build_column_names(num_series)]) + "\n"
    return len(header.encode("utf-8"))


def estimate_row_bytes(num_series: int) -> int:
    # date + (comma + value) per data column + newline
    return len(TIMESTAMP_EXAMPLE) + num_series * (1 + len(VALUE_EXAMPLE)) + 1


def estimate_total_bytes(n_rows: int, num_series: int) -> int:
    return estimate_header_bytes(num_series) + (n_rows * estimate_row_bytes(num_series))


def infer_rows_from_size(target_bytes: int, num_series: int) -> int:
    header_bytes = estimate_header_bytes(num_series)
    row_bytes = estimate_row_bytes(num_series)
    missing_after_header = max(0, target_bytes - header_bytes)
    rows = max(1, math.ceil(missing_after_header / row_bytes))
    while estimate_total_bytes(rows, num_series) < target_bytes:
        rows += 1
    return rows


def infer_num_series_from_size(target_bytes: int, n_rows: int) -> int:
    if n_rows <= 0:
        raise ValueError("n_rows must be > 0")

    low, high = 1, 1
    while estimate_total_bytes(n_rows, high) < target_bytes:
        high *= 2
        if high > 1_000_000:
            raise ValueError("Required columns exceed 1,000,000; reduce target size or increase rows.")

    while low < high:
        mid = (low + high) // 2
        if estimate_total_bytes(n_rows, mid) >= target_bytes:
            high = mid
        else:
            low = mid + 1

    return low


def resolve_output_path(output_target: str, size_gb: float, num_series: int) -> Path:
    path = Path(output_target)
    if not path.is_absolute():
        path = Path.cwd() / path

    if path.suffix.lower() == ".csv":
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    path.mkdir(parents=True, exist_ok=True)
    size_text = str(size_gb).replace(".", "p")
    return path / f"synthetic_{size_text}gb_c{num_series}.csv"


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def generate_dataset(
    n_rows: int,
    num_series: int,
    output_path: Path,
    freq: str,
    seed: int,
    noise_scale: float,
    chunk_rows: int,
) -> None:
    if n_rows <= 0:
        raise ValueError("n_rows must be > 0")
    if num_series <= 0:
        raise ValueError("num_series must be > 0")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be > 0")
    if noise_scale < 0:
        raise ValueError("noise_scale must be >= 0")

    freq_map = {
        "s": timedelta(seconds=1),
        "sec": timedelta(seconds=1),
        "second": timedelta(seconds=1),
        "min": timedelta(minutes=1),
        "h": timedelta(hours=1),
        "d": timedelta(days=1),
    }
    if freq not in freq_map:
        raise ValueError("freq must be one of: s, sec, second, min, h, d")

    rng = np.random.default_rng(seed)

    seconds_per_step = {
        "s": 1,
        "sec": 1,
        "second": 1,
        "min": 60,
        "h": 3600,
        "d": 86400,
    }[freq]
    day_period = max(1, int((24 * 60 * 60) / seconds_per_step))
    week_period = max(1, day_period * 7)

    # Values are intentionally normalized to keep size estimation stable with float_format='%.6f'.
    base_level = rng.uniform(0.25, 0.75, size=(1, num_series)).astype(np.float32)
    daily_amp = rng.uniform(0.03, 0.20, size=(1, num_series)).astype(np.float32)
    weekly_amp = rng.uniform(0.01, 0.10, size=(1, num_series)).astype(np.float32)
    trend = rng.uniform(-0.00002, 0.00002, size=(1, num_series)).astype(np.float32)
    phase_daily = rng.uniform(0.0, 2.0 * np.pi, size=(1, num_series)).astype(np.float32)
    phase_weekly = rng.uniform(0.0, 2.0 * np.pi, size=(1, num_series)).astype(np.float32)

    columns = build_column_names(num_series)
    current_time = pd.Timestamp(TIMESTAMP_EXAMPLE)
    time_step = freq_map[freq]

    print(f"Writing dataset to: {output_path}")
    print(f"Rows: {n_rows}")
    print(f"Columns after date: {num_series}")
    print(f"Frequency: {freq}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    first_write = True
    generated_rows = 0
    chunk_idx = 0

    while generated_rows < n_rows:
        current_chunk_rows = min(chunk_rows, n_rows - generated_rows)
        end_row = generated_rows + current_chunk_rows
        chunk_idx += 1

        if chunk_idx % 20 == 0 or end_row == n_rows or chunk_idx == 1:
            print(f"Creating chunk {chunk_idx}... rows {generated_rows} to {end_row}")

        t = np.arange(generated_rows, end_row, dtype=np.float32)[:, None]
        values = (
            base_level
            + daily_amp * np.sin((2.0 * np.pi * t / day_period) + phase_daily)
            + weekly_amp * np.sin((2.0 * np.pi * t / week_period) + phase_weekly)
            + (trend * t)
        )
        values += rng.normal(0.0, noise_scale, size=values.shape).astype(np.float32)
        values = np.clip(values, a_min=0.0, a_max=1.0)

        timestamps = pd.date_range(start=current_time, periods=current_chunk_rows, freq=freq)
        current_time = timestamps[-1] + time_step

        df_chunk = pd.DataFrame(values, columns=columns)
        df_chunk.insert(0, "date", timestamps)

        df_chunk.to_csv(
            output_path,
            index=False,
            header=first_write,
            mode="w" if first_write else "a",
            float_format="%.6f",
            date_format="%Y-%m-%d %H:%M:%S",
            lineterminator="\n",
        )
        first_write = False
        generated_rows = end_row

    print("Dataset generation complete.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic traffic-like CSV by target size (GB). "
            "You can optionally pin rows or columns."
        )
    )
    parser.add_argument(
        "--gbyte",
        "--size_gb",
        type=float,
        required=True,
        help="Target file size in GB (example: 1, 0.1)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Optional fixed row count; columns will be inferred from size",
    )
    parser.add_argument(
        "--columns",
        "--series",
        "--num-series",
        dest="num_series",
        type=int,
        default=None,
        help="Optional fixed number of data columns; rows will be inferred from size",
    )
    parser.add_argument(
        "--output_dir",
        "--output",
        "-o",
        dest="output_target",
        type=str,
        required=True,
        help="Required output CSV path or output directory",
    )
    parser.add_argument(
        "--freq",
        "-f",
        type=str,
        default="min",
        choices=["s", "sec", "second", "min", "h", "d"],
        help="Timestamp frequency: s/sec/second, min, h, or d",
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
        default=0.03,
        help="Noise level in normalized value space",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=10000,
        help="Rows per write chunk",
    )

    args = parser.parse_args()

    if args.gbyte <= 0:
        parser.error("--gbyte must be > 0")
    if args.rows is not None and args.rows <= 0:
        parser.error("--rows must be > 0")
    if args.num_series is not None and args.num_series <= 0:
        parser.error("--columns must be > 0")

    if args.rows is not None and args.num_series is not None:
        parser.error(
            "Do not set both --rows and --columns with --gbyte. "
            "Remove one of them."
        )

    target_bytes = int(args.gbyte * (1024 ** 3))

    if args.rows is not None:
        n_rows = args.rows
        num_series = infer_num_series_from_size(target_bytes, n_rows)
        strategy = "fixed rows + inferred columns"
    elif args.num_series is not None:
        num_series = args.num_series
        n_rows = infer_rows_from_size(target_bytes, num_series)
        strategy = "fixed columns + inferred rows"
    else:
        num_series = DEFAULT_COLUMNS_SIZE_ONLY
        n_rows = infer_rows_from_size(target_bytes, num_series)
        strategy = f"size only + fixed default columns ({DEFAULT_COLUMNS_SIZE_ONLY})"

    estimated_bytes = estimate_total_bytes(n_rows, num_series)
    output_path = resolve_output_path(args.output_target, args.gbyte, num_series)

    print("Generation strategy:", strategy)
    print(f"Target size: {format_bytes(target_bytes)} ({args.gbyte} GB)")
    print(f"Estimated size: {format_bytes(estimated_bytes)}")
    print(f"Estimated shape: rows={n_rows}, columns(after date)={num_series}")

    generate_dataset(
        n_rows=n_rows,
        num_series=num_series,
        output_path=output_path,
        freq=args.freq,
        seed=args.seed,
        noise_scale=args.noise_scale,
        chunk_rows=args.chunk_rows,
    )

    actual_bytes = output_path.stat().st_size
    print(f"Actual file size: {format_bytes(actual_bytes)}")
    print(f"Saved file: {output_path}")


if __name__ == "__main__":
    main()
