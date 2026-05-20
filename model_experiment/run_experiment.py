import argparse
import sys
import os
import time
import pandas as pd
from pathlib import Path
import importlib.util


def format_time_hms(seconds: float) -> str:
    """Convert seconds to HH:MM:SS format."""
    if seconds is None or pd.isna(seconds):
        return ""
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def add_formatted_time_columns(results_df: pd.DataFrame) -> pd.DataFrame:
    """Add HH:MM:SS columns for runtime metrics that are stored in seconds."""
    time_columns = {
        "time_total_s": "time_formatted",
        "load_dataset_time_s": "load_dataset_time_formatted",
        "train_model_time_s": "train_model_time_formatted",
        "ray_put_time_s": "ray_put_time_formatted",
        "ray_get_time_s": "ray_get_time_formatted",
        "ray_overhead_time_s": "ray_overhead_time_formatted",
    }
    for source_col, formatted_col in time_columns.items():
        if source_col in results_df.columns:
            results_df[formatted_col] = results_df[source_col].apply(format_time_hms)
    return results_df


def add_runtime_summary_metrics(summary_data: dict, results_df: pd.DataFrame) -> dict:
    """Add per-trial average runtime metrics to the summary row."""
    summary_time_columns = {
        "load_dataset_time_s": "avg_load_dataset_time_s",
        "train_model_time_s": "avg_train_model_time_s",
        "ray_put_time_s": "avg_ray_put_time_s",
        "ray_get_time_s": "avg_ray_get_time_s",
        "ray_overhead_time_s": "avg_ray_overhade_time_s",
    }
    for source_col, summary_col in summary_time_columns.items():
        if source_col not in results_df.columns:
            continue
        values = pd.to_numeric(results_df[source_col], errors="coerce").dropna()
        if values.empty:
            continue

        mean_value = float(values.mean())
        summary_data[summary_col] = mean_value
        summary_data[f"{summary_col.removesuffix('_s')}_formatted"] = format_time_hms(mean_value)

    if "ray_overhead_time_s" in results_df.columns:
        values = pd.to_numeric(results_df["ray_overhead_time_s"], errors="coerce").dropna()
        if not values.empty:
            total_value = float(values.sum())
            summary_data["total_ray_overhade_time_s"] = total_value
            summary_data["total_ray_overhade_time_formatted"] = format_time_hms(total_value)

    return summary_data


def load_experiment_class(file_path: str, class_name: str):
    try:
        parent_dir = Path(file_path).parent.parent.parent
        if str(parent_dir) not in sys.path:
            sys.path.insert(0, str(parent_dir))
        
        spec = importlib.util.spec_from_file_location("experiment_module", file_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, class_name)
    except Exception as e:
        print(f"Error loading experiment class from {file_path}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Run Ray Tune Experiments for Time Series Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    # Required arguments
    parser.add_argument(
        "--model", 
        type=str, 
        required=True,
        choices=[
            "tide",
            "tide_gluonts",
            "itransformer_gluonts",
            "dlinear",
            "dlinear_gluonts",
            "patchtst",
            "patchtst_gluonts",
            "timesfm",
            "chronos2",
        ],
        help="Model experiment to run"
    )
    parser.add_argument(
        "--data", 
        type=str, 
        required=True,
        help="Path to the input data file (CSV)"
    )
    
    # Config file arguments
    parser.add_argument(
        "--model_config",
        type=str,
        default=None,
        help="Path to model config JSON file (fixed parameters)"
    )
    parser.add_argument(
        "--tune_config",
        type=str,
        default=None,
        help="Path to Ray Tune config JSON file (search space)"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Path to output CSV file"
    )
    parser.add_argument(
        "--time",
        action="store_true",
        help="Measure total experiment time"
    )
    parser.add_argument(
        "--log_sys_usage",
        action="store_true",
        help="Log system usage (CPU/GPU)"
    )
    parser.add_argument(
        "--max_concurrent",
        type=int,
        default=None,
        help="Maximum number of concurrent trials (overrides config file)"
    )
    parser.add_argument(
        "--num_trials",
        type=int,
        default=None,
        help="Total number of trials to run (overrides num_samples in tune config)"
    )
    parser.add_argument(
        "--use_shm",
        action="store_true",
        help="Use SHM-backed dataset with Ray actor caching (zero-copy)",
    )
    
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent
    
    model_map = {
        "tide": (
            "models/tide_experiment/tide_experiment.py",
            "TiDEExperiment",
            "configs/tide_experiment"
        ),
        "tide_gluonts": (
            "models/tide_gluonts_experiment/tide_gluonts_experiment.py",
            "TiDEGluontsExperiment",
            "configs/tide_gluonts_experiment"
        ),
        "itransformer_gluonts": (
            "models/itransformer_gluonts_experiment/itransformer_gluonts_experiment.py",
            "ITransformerGluontsExperiment",
            "configs/itransformer_gluonts_experiment"
        ),
        "dlinear": (
            "models/dlinear_experiment/dlinear_experiment.py",
            "DLinearExperiment",
            "configs/dlinear_experiment"
        ),
        "dlinear_gluonts": (
            "models/dlinear_gluonts_experiment/dlinear_gluonts_experiment.py",
            "DLinearGluontsExperiment",
            "configs/dlinear_gluonts_experiment"
        ),
        "patchtst": (
            "models/patchtst_experiment/patchtst_experiment.py",
            "PatchTSTExperiment",
            "configs/patchtst_experiment"
        ),
        "patchtst_gluonts": (
            "models/patchtst_gluonts_experiment/patchtst_gluonts_experiment.py",
            "PatchTSTGluontsExperiment",
            "configs/patchtst_gluonts_experiment"
        ),
        "timesfm": (
            "models/timesfm_experiment/timesfm_experiment.py",
            "TimesFMExperiment",
            "configs/timesfm_experiment"
        ),
        "chronos2": (
            "models/chronos2_experiment/chronos2_experiment.py",
            "Chronos2Experiment",
            "configs/chronos2_experiment"
        ),
    }
    
    if args.model not in model_map:
        print(f"Error: Unknown model '{args.model}'")
        print(f"Available models: {list(model_map.keys())}")
        return 1
    
    file_path, class_name, default_config_dir = model_map[args.model]
    full_file_path = base_dir / file_path
    
    if not full_file_path.exists():
        print(f"Error: Model file not found at {full_file_path}")
        return 1
    
    # Resolve data path
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = Path.cwd() / data_path
    
    if not data_path.exists():
        print(f"Error: Data file not found at {data_path}")
        return 1
    
    print(f"Loading {class_name} from {file_path}...")
    ExperimentClass = load_experiment_class(str(full_file_path), class_name)
    
    if ExperimentClass is None:
        print("Failed to load experiment class.")
        return 1
    
    # Create experiment instance
    experiment = ExperimentClass()
    print(f"Created experiment: {experiment.name}")
    
    # Resolve config paths (use defaults if not provided)
    default_config_path = base_dir / default_config_dir
    
    model_config_path = args.model_config
    if model_config_path is None:
        model_config_path = default_config_path / "example_model_config.json"
    else:
        model_config_path = Path(model_config_path)
        if not model_config_path.is_absolute():
            model_config_path = Path.cwd() / model_config_path
    
    tune_config_path = args.tune_config
    if tune_config_path is None:
        tune_config_path = default_config_path / "example_tune_config.json"
    else:
        tune_config_path = Path(tune_config_path)
        if not tune_config_path.is_absolute():
            tune_config_path = Path.cwd() / tune_config_path
    
    # Load configs
    print(f"\n{'='*50}")
    print("Loading configurations...")
    print(f"{'='*50}")
    
    # Load model config
    if model_config_path.exists():
        experiment.load_model_config(str(model_config_path))
    else:
        print(f"Warning: Model config not found at {model_config_path}")
        print("Using default model config")
    
    # Load tune config
    if tune_config_path.exists():
        experiment.load_tune_config(str(tune_config_path))
    else:
        print(f"Warning: Tune config not found at {tune_config_path}")
        print("Using default tune config")
    
    # Run experiment
    print(f"\n{'='*50}")
    print(f"Running {experiment.name} experiment...")
    print(f"{'='*50}")
    print(f"Data: {data_path}")
    
    try:
        # Only measure time if --time flag is set
        if args.time:
            start_time = time.perf_counter()
        
        results = experiment.run_experiment(
            str(data_path),
            output_file=args.output_file,
            time_tracking=args.time,
            log_sys_usage=args.log_sys_usage,
            max_concurrent=args.max_concurrent,
            num_trials=args.num_trials,
            use_shm=args.use_shm,
        )
        
        # Only calculate total time if --time flag is set
        if args.time:
            end_time = time.perf_counter()
            total_time = end_time - start_time
        else:
            total_time = None
        
        results_df = results["results_df"]
        global_avg_metrics = results.get("global_avg_metrics", {})
        
        # Save detailed results
        if args.output_file:
            output_path = Path(args.output_file)
            output_dir = output_path.parent
            if not output_dir.exists():
                output_dir.mkdir(parents=True, exist_ok=True)
            
            # Filter columns based on flags
            if args.time and not args.log_sys_usage:
                # Keep only time-related columns (remove perf/ columns)
                time_cols = [col for col in results_df.columns if not col.startswith("perf/")]
                results_df = results_df[time_cols]
                results_df = add_formatted_time_columns(results_df)
                    
            elif args.log_sys_usage and not args.time:
                # Keep performance columns + time_total_s (time per trial is always kept)
                runtime_cols = [
                    "time_total_s",
                    "load_dataset_time_s",
                    "train_model_time_s",
                    "ray_put_time_s",
                    "ray_get_time_s",
                    "ray_overhead_time_s",
                ]
                keep_cols = [col for col in results_df.columns if col.startswith("perf/") or col.startswith("config/") or col in ["model_parameters", "trial_id", "date", "pid", "hostname", "node_ip", "timestamp", "dataset_key", "ray_cache_hit", *runtime_cols]]
                results_df = results_df[keep_cols]
                results_df = add_formatted_time_columns(results_df)
                # Remove time-related metrics from global_avg_metrics (summary only)
                global_avg_metrics = {
                    k: v
                    for k, v in global_avg_metrics.items()
                    if k.startswith("avg_perf/")
                    or k.startswith("peak_perf/")
                    or k.startswith("active_avg_perf/")
                }
                
            elif args.time and args.log_sys_usage:
                # If both flags are set, keep everything
                results_df = add_formatted_time_columns(results_df)
            else:
                # No flags set - keep everything
                results_df = add_formatted_time_columns(results_df)
            
            results_df.to_csv(output_path, index=False)
            print(f"[{experiment.name}] Saved results to: {output_path}")
            
            # Save summary results
            summary_path = output_dir / f"summary_{output_path.name}"
            
            summary_data = {"model": experiment.name}
            
            # Add time metrics only if --time flag is set
            if args.time:
                summary_data["total_experiment_time_sec"] = total_time
                summary_data["total_experiment_time_formatted"] = format_time_hms(total_time)
            
            summary_data["date"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            summary_data.update(global_avg_metrics)
            summary_data = add_runtime_summary_metrics(summary_data, results_df)
            
            summary_df = pd.DataFrame([summary_data])
            summary_df.to_csv(summary_path, index=False)
            print(f"[{experiment.name}] Saved summary to: {summary_path}")
            
        print(f"\n{'='*50}")
        print(f"Experiment completed successfully!")
        print(f"{'='*50}")
        return 0
    except Exception as e:
        print(f"\nError running experiment: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
