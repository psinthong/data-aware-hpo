import argparse
import sys
import time
from pathlib import Path

from class_experiment import ShmModeNotSupportedError
from experiment_registry import MODEL_REGISTRY, load_experiment_class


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
        choices=sorted(MODEL_REGISTRY),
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
        help="Maximum number of concurrent trials. If omitted, runs 1 at a time."
    )
    parser.add_argument(
        "--num_trials",
        type=int,
        default=None,
        help="Total Ray Tune trials to run. If omitted, runs 1 trial."
    )
    parser.add_argument(
        "--use_shm",
        action="store_true",
        dest="use_shm",
        help="Use SHM-backed dataset with Ray actor caching (zero-copy)",
    )
    parser.add_argument(
        "--use_ordered_search",
        action="store_true",
        help="Run trials with OrderByParamSearch using ordered_search in tune config",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Seed the Ray Tune trial generator AND each trial's training RNG "
            "(torch/numpy/random, via config['train_seed']). Two runs sharing a "
            "seed draw the same multiset of trial configs (ordered or unordered) "
            "and, for a shared config, train from the same weight init/dropout/"
            "shuffle draws -- e.g. a baseline vs. --use_shm run become "
            "comparable instead of differing on unrelated randomness. Omit for "
            "Ray Tune's default unseeded behaviour."
        ),
    )
    
    args = parser.parse_args()

    import pandas as pd
    from result_summary import (
        RUNTIME_COLUMNS,
        add_formatted_time_columns,
        add_runtime_summary_metrics,
        filter_global_system_metrics,
        format_time_hms,
    )
    
    base_dir = Path(__file__).parent
    
    if args.model not in MODEL_REGISTRY:
        print(f"Error: Unknown model '{args.model}'")
        print(f"Available models: {list(MODEL_REGISTRY.keys())}")
        return 1
    
    model_spec = MODEL_REGISTRY[args.model]
    file_path = model_spec.file_path
    class_name = model_spec.class_name
    default_config_dir = model_spec.config_dir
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
    try:
        ExperimentClass = load_experiment_class(str(full_file_path), class_name)
    except Exception as e:
        print(f"Error loading experiment class from {full_file_path}: {e}")
        import traceback

        traceback.print_exc()
        return 1
    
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
            use_ordered_search=args.use_ordered_search,
            seed=args.seed,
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
                keep_cols = [col for col in results_df.columns if col.startswith("perf/") or col.startswith("config/") or col in ["model_parameters", "trial_id", "date", "pid", "hostname", "node_ip", "timestamp", "dataset_key", "ray_cache_hit", *RUNTIME_COLUMNS]]
                results_df = results_df[keep_cols]
                results_df = add_formatted_time_columns(results_df)
                # Remove time-related metrics from global_avg_metrics (summary only)
                global_avg_metrics = filter_global_system_metrics(global_avg_metrics)
                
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
    except ShmModeNotSupportedError as e:
        print(f"\nError: {e}")
        return 1
    except Exception as e:
        print(f"\nError running experiment: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
