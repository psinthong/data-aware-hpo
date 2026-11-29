"""Baseline vs. SHM Ray Tune HPO on public long-term forecasting benchmarks.

Runs one model on one TSLib-format dataset (ETTm1, ECL, Traffic) twice -- once
with every trial parsing the CSV itself (baseline), once with the shared
zero-copy dataset (--use_shm) -- then checks that SHM was actually used and
that both arms reached the same result.

    python experiments/public_benchmark/run_public.py \\
        --model patchtst_gluonts --dataset ETTm1 --data_path /data/ETTm1.csv

Model and search space are exactly the synthetic-data study's: the model's
configs/<model>_experiment/example_{model,tune}_config.json. Only the data side
changes: each dataset keeps its native sampling frequency (the tune config's
freq search and ordered_search are dropped, so one dataset = one SHM cache key)
and only its training split (TSLib/TFB borders) is used.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ME_DIR = HERE.parents[1]  # model_experiment/
sys.path[:0] = [str(ME_DIR), str(HERE.parent / "main_study")]
from check_best_trial import check_model  # noqa: E402
from experiment_registry import MODEL_REGISTRY  # noqa: E402

# name -> (TSLib file name, native freq, training split). The split is a row
# count for ETT (TSLib's fixed 12-month border) and a fraction otherwise (7:1:2).
DATASETS = {
    "ETTm1": ("ETTm1.csv", "15min", 12 * 30 * 24 * 4),
    "ECL": ("electricity.csv", "h", 0.7),
    "Traffic": ("traffic.csv", "h", 0.7),
}
SHM_MODELS = ["patchtst_gluonts", "dlinear_gluonts", "tide_gluonts", "timesfm", "chronos2"]
HORIZON_KEY = {"timesfm": "horizon_len"}  # every other model: prediction_length


def slice_train(raw: Path, dataset: str) -> Path:
    """Write the header + training rows to train/<dataset>_train.csv, once."""
    out = raw.parent / "train" / f"{dataset}_train.csv"
    if out.exists():
        return out
    split = DATASETS[dataset][2]
    with raw.open() as f:
        n_rows = sum(1 for _ in f) - 1
    n_train = split if isinstance(split, int) else int(n_rows * split)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".tmp{os.getpid()}")  # per-process: both arm jobs may slice at once
    with raw.open() as src, tmp.open("w") as dst:
        for i, line in enumerate(src):
            if i > n_train:
                break
            dst.write(line)
    tmp.replace(out)  # atomic: a crashed run never leaves a truncated file behind
    print(f"[data] {raw} -> {out} ({n_train}/{n_rows} rows)")
    return out


def write_configs(model: str, dataset: str, horizon: int, out_dir: Path,
                  model_config: Path | None = None) -> tuple[Path, Path]:
    """Copy the model's synthetic-study configs into out_dir, pinned to the dataset's native freq."""
    config_dir = ME_DIR / MODEL_REGISTRY[model].config_dir
    model_cfg = json.loads((model_config or config_dir / "example_model_config.json").read_text())
    model_cfg["freq"] = DATASETS[dataset][1]
    model_cfg[HORIZON_KEY.get(model, "prediction_length")] = horizon
    tune_cfg = json.loads((config_dir / "example_tune_config.json").read_text())
    for key in ("freq", "ordered_search"):  # a freq search would resample: one key per value
        tune_cfg.pop(key, None)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = out_dir / "model_config.json", out_dir / "tune_config.json"
    for path, cfg in zip(paths, (model_cfg, tune_cfg)):
        path.write_text(json.dumps(cfg, indent=4) + "\n")
    return paths


def run_arm(args, arm: str, data: Path, model_cfg: Path, tune_cfg: Path, out_dir: Path) -> None:
    """One arm per subprocess, so no Ray session or cache actor leaks between arms."""
    cmd = [
        sys.executable, str(ME_DIR / "run_experiment.py"),
        "--model", args.model, "--data", str(data),
        "--model_config", str(model_cfg), "--tune_config", str(tune_cfg),
        "--max_concurrent", str(args.max_concurrent), "--num_trials", str(args.num_trials),
        "--seed", str(args.seed), "--time", "--log_sys_usage",
        "--output_file", str(out_dir / f"{arm}.csv"),
    ] + (["--use_shm"] if arm == "shm" else [])
    print(f"[run] {arm}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ME_DIR, check=True)


def _rows(path: Path) -> list[dict]:
    with path.open() as f:
        # NULs can appear when a write on shared storage is cut off mid-flush.
        return list(csv.DictReader(line.replace("\0", "") for line in f))


def check_shm(out_dir: Path, model: str) -> bool:
    """SHM arm must parse the CSV exactly once; both arms must agree on configs and best trial."""
    ok = True
    for arm in ("baseline", "shm"):
        s = _rows(out_dir / f"summary_{arm}.csv")[0]
        print(f"[result] {arm:8s} total={float(s['total_experiment_time_sec']):8.1f}s "
              f"mean_load={float(s['avg_load_dataset_time_s']):.3f}s")
    base, shm = (float(_rows(out_dir / f"summary_{a}.csv")[0]["total_experiment_time_sec"])
                 for a in ("baseline", "shm"))
    print(f"[result] SHM wall-clock saving: {(base - shm) / base * 100:.1f}%")

    trials = _rows(out_dir / "shm.csv")
    cold = [t for t in trials if float(t.get("ray_cache_hit") or 0) == 0]
    loads = sorted(float(t["load_dataset_time_s"]) for t in trials)
    print(f"[check] cache misses: {len(cold)} of {len(trials)} trials (expect 1); "
          f"load_dataset_time_s min/median/max = {loads[0]:.3f}/{loads[len(loads) // 2]:.3f}/{loads[-1]:.3f}")
    if len(cold) != 1:
        print("[check] FAIL: expected exactly one cold load -- a sampled param is leaking into the cache key")
        ok = False

    res = check_model(out_dir.parent, model)
    print(f"[check] same config multiset: {res.get('config_match')}; same best trial: {res['status']} "
          f"(loss baseline={res.get('base_loss')} shm={res.get('shm_loss')})")
    if res.get("config_match") != "PASS" or res["status"] != "PASS":
        print(f"[check] FAIL: {res.get('detail', 'baseline and SHM arms disagree')}")
        ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=SHM_MODELS)
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--data_path", type=Path,
                    help="the dataset's raw TSLib CSV, or the directory that holds it")
    # For timing, run each arm as its own job and then `--arm check`: back-to-back
    # arms in one process share a warm node, which flatters whichever runs second.
    ap.add_argument("--arm", default="both", choices=["both", "baseline", "shm", "check"])
    ap.add_argument("--num_trials", type=int, default=40)
    ap.add_argument("--max_concurrent", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--model_config", type=Path,
                    help="override example_model_config.json, e.g. to point model_id at a local checkpoint")
    ap.add_argument("--output_dir", type=Path, default=HERE / "results-public")
    args = ap.parse_args()

    out_dir = (args.output_dir / args.dataset / args.model).resolve()
    if args.arm == "check":
        return 0 if check_shm(out_dir, args.model) else 1
    if args.data_path is None:
        ap.error("--data_path is required unless --arm check")
    raw = args.data_path.absolute()  # not resolve(): keep train/ next to a symlinked CSV
    if raw.is_dir():
        raw = raw / DATASETS[args.dataset][0]
    if not raw.is_file():
        ap.error(f"dataset file not found: {raw}")

    data = slice_train(raw, args.dataset)
    model_cfg, tune_cfg = write_configs(args.model, args.dataset, args.horizon, out_dir, args.model_config)
    arms = ["baseline", "shm"] if args.arm == "both" else [args.arm]
    for arm in arms:
        run_arm(args, arm, data, model_cfg, tune_cfg, out_dir)
    if args.arm == "both":
        return 0 if check_shm(out_dir, args.model) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
