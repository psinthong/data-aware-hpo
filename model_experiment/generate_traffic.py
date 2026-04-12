"""
Generate Synthetic Traffic Data by Copying and Repeating Original Data
Copies the first 10,000 rows of traffic.csv and repeats them with continuous timestamps
"""

import argparse
from datetime import datetime, timedelta

import pandas as pd


def generate_traffic_by_repeating(original_file, n_repeats, output_file=None, freq='h'):
    """
    Generate synthetic traffic data by repeating the first 10,000 rows

    Parameters:
    -----------
    original_file : str
        Path to original traffic.csv file
    n_repeats : int
        Number of times to repeat the 10,000 rows
    output_file : str, optional
        Path to save generated data
    freq : str
        Frequency: 'min' for minute, 'h' for hour, 'd' for day

    Returns:
    --------
    DataFrame with synthetic traffic data (only returned if output_file is None)
    """
    print(f"Reading original traffic data from: {original_file}")

    # Read the original traffic.csv file
    df_original = pd.read_csv(original_file, nrows=10001)

    print(f"Original data shape (with header): {df_original.shape}")
    print(f"Columns: {df_original.columns.tolist()[:5]}... (first 5)")

    # Take first 10,000 rows
    df_base = df_original.head(10000).copy()

    print(f"Base data shape: {df_base.shape}")
    print(f"Number of columns: {len(df_base.columns)}")

    # First column is 'date' (timestamp)
    timestamp_col = df_base.columns[0]

    # Try to parse timestamps
    try:
        print(f"\nFirst timestamp (raw): {df_base[timestamp_col].iloc[0]}")
        print(f"Last timestamp (raw): {df_base[timestamp_col].iloc[-1]}")

        df_base[timestamp_col] = pd.to_datetime(df_base[timestamp_col], format='%Y-%m-%d %H:%M:%S')
        start_time = df_base[timestamp_col].iloc[0]

    except Exception as e:
        print(f"Warning: Could not parse timestamps: {e}")
        start_time = pd.to_datetime('2016-07-01 00:00:00')

    print(f"\nGenerating synthetic data with {n_repeats} repeats...")
    print(f"Total rows will be: {len(df_base) * n_repeats}")

    # Determine time delta based on frequency
    freq_map = {
        'min': timedelta(minutes=1),
        'h': timedelta(hours=1),
        'd': timedelta(days=1)
    }
    if freq not in freq_map:
        print(f"Warning: Unknown frequency '{freq}', using 'h' (hourly)")
        freq = 'h'
    time_step = freq_map[freq]

    # Calculate total time covered
    total_rows = len(df_base) * n_repeats
    if freq == 'min':
        total_time = f"{total_rows / 60 / 24:.1f} days"
    elif freq == 'h':
        total_time = f"{total_rows / 24 / 365:.1f} years"
    else:
        total_time = f"{total_rows / 365:.1f} years"

    print(f"Frequency: {freq} ({time_step})")
    print(f"Total time covered: {total_time}")

    current_time = start_time
    print(f"Starting timestamp: {current_time}")

    # STREAMING MODE: Write directly to file to avoid OOM
    if output_file:
        print(f"\n[Streaming Mode] Writing directly to: {output_file}")

        first_write = True
        for repeat_idx in range(n_repeats):
            if repeat_idx % 50 == 0 or repeat_idx == n_repeats - 1:
                print(f"Creating repeat {repeat_idx + 1}/{n_repeats}... (timestamp: {current_time})")

            # Copy the base data
            df_repeat = df_base.copy()

            # Update timestamps using vectorized operation
            timestamps = pd.date_range(start=current_time, periods=len(df_repeat), freq=freq)
            df_repeat[timestamp_col] = timestamps
            current_time = timestamps[-1] + time_step

            # Write to file (append mode after first write)
            if first_write:
                df_repeat.to_csv(output_file, index=False, header=True, mode='w')
                first_write = False
            else:
                df_repeat.to_csv(output_file, index=False, header=False, mode='a')

        print(f"\nSynthetic data saved successfully!")
        print(f"Final timestamp: {current_time - time_step}")
        return None

    # IN-MEMORY MODE: Only for small datasets (when no output_file)
    else:
        print("\n[In-Memory Mode] Storing all data in memory...")
        repeated_dfs = []

        for repeat_idx in range(n_repeats):
            print(f"Creating repeat {repeat_idx + 1}/{n_repeats}... (Starting from: {current_time})")

            df_repeat = df_base.copy()
            timestamps = pd.date_range(start=current_time, periods=len(df_repeat), freq=freq)
            df_repeat[timestamp_col] = timestamps
            current_time = timestamps[-1] + time_step

            print(f"  Repeat {repeat_idx + 1} ends at: {df_repeat[timestamp_col].iloc[-1]}")
            repeated_dfs.append(df_repeat)

        print("\nConcatenating all repeated data...")
        df_synthetic = pd.concat(repeated_dfs, ignore_index=True)

        print(f"\nSynthetic data generated successfully!")
        print(f"Final shape: {df_synthetic.shape}")
        print(f"Date range: {df_synthetic[timestamp_col].iloc[0]} to {df_synthetic[timestamp_col].iloc[-1]}")

        print(f"\nFirst few rows:")
        print(df_synthetic.head(3))
        print(f"\nLast few rows:")
        print(df_synthetic.tail(3))

        return df_synthetic


def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic traffic data by repeating first 10,000 rows'
    )
    parser.add_argument('--input', '-i', type=str,
                       default='dataset/traffic/traffic.csv',
                       help='Path to original traffic.csv file')
    parser.add_argument('--repeats', '-r', type=int, required=True,
                       help='Number of times to repeat the 10,000 rows')
    parser.add_argument('--output', '-o', type=str,
                       default='dataset/traffic/synthetic_traffic_copy.csv',
                       help='Path to save synthetic data')
    parser.add_argument('--freq', '-f', type=str, default='h',
                       choices=['min', 'h', 'd'],
                       help="Frequency: 'min' (minute), 'h' (hour), 'd' (day). Use 'min' to avoid overflow for large datasets")

    args = parser.parse_args()

    # Generate synthetic data
    generate_traffic_by_repeating(
        original_file=args.input,
        n_repeats=args.repeats,
        output_file=args.output,
        freq=args.freq
    )


if __name__ == '__main__':
    main()
