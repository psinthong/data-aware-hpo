from typing import Dict

import pandas as pd


RUNTIME_COLUMNS = [
    "time_total_s",
    "load_dataset_time_s",
    "train_model_time_s",
    "ray_put_time_s",
    "ray_get_time_s",
    "ray_overhead_time_s",
]


def format_time_hms(seconds: float) -> str:
    if seconds is None or pd.isna(seconds):
        return ""
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def add_formatted_time_columns(results_df: pd.DataFrame) -> pd.DataFrame:
    for source_col in RUNTIME_COLUMNS:
        if source_col in results_df.columns:
            formatted_col = source_col.removesuffix("_s") + "_formatted"
            if source_col == "time_total_s":
                formatted_col = "time_formatted"
            results_df[formatted_col] = results_df[source_col].apply(format_time_hms)
    return results_df


def add_runtime_summary_metrics(
    summary_data: Dict[str, object],
    results_df: pd.DataFrame,
) -> Dict[str, object]:
    summary_time_columns = {
        "load_dataset_time_s": "avg_load_dataset_time_s",
        "train_model_time_s": "avg_train_model_time_s",
        "ray_put_time_s": "avg_ray_put_time_s",
        "ray_get_time_s": "avg_ray_get_time_s",
        "ray_overhead_time_s": "avg_ray_overhead_time_s",
    }

    for source_col, summary_col in summary_time_columns.items():
        if source_col not in results_df.columns:
            continue
        values = pd.to_numeric(results_df[source_col], errors="coerce").dropna()
        if values.empty:
            continue

        mean_value = float(values.mean())
        summary_data[summary_col] = mean_value
        summary_data[f"{summary_col.removesuffix('_s')}_formatted"] = format_time_hms(
            mean_value
        )

    if "ray_overhead_time_s" in results_df.columns:
        values = pd.to_numeric(results_df["ray_overhead_time_s"], errors="coerce").dropna()
        if not values.empty:
            total_value = float(values.sum())
            summary_data["total_ray_overhead_time_s"] = total_value
            summary_data["total_ray_overhead_time_formatted"] = format_time_hms(
                total_value
            )

    return summary_data


def filter_global_system_metrics(global_avg_metrics: Dict[str, object]) -> Dict[str, object]:
    return {
        k: v
        for k, v in global_avg_metrics.items()
        if k.startswith("avg_perf/")
        or k.startswith("peak_perf/")
        or k.startswith("active_avg_perf/")
    }
