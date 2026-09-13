"""Aggregate the 10 GB main-study cells into the PROGRESS-REPORT.md format.

Walks results-main10gb/<model>/{baseline,shm}.csv (each written by
run_experiment.py, one row per trial, plus a companion summary_<arm>.csv).
Prints the same shape as sections 1-3's tables: runtime % saved, RAM %
saved, GPU % improved, with OOM handled explicitly rather than as a missing
row.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import pandas as pd

MODEL_LABELS = {
    "dlinear_gluonts": "D-Linear", "tide_gluonts": "TiDE",
    "patchtst_gluonts": "PatchTST", "chronos2": "Chronos-2",
    "timesfm": "TimesFM 2.5",
}


def cell(root: Path, model: str):
    d = root / model
    out = {"model": MODEL_LABELS.get(model, model)}
    for arm in ("baseline", "shm"):
        s = d / f"summary_{arm}.csv"
        if not s.exists():
            out[arm] = None
            continue
        row = pd.read_csv(s).iloc[0]
        # Column names verified against a real summary CSV
        # (results-paper-unbounded/.../summary_shm_only.csv):
        # avg_perf/ram_util_percent, avg_perf/gpu_util_percent{0..3}.
        gpu_cols = [c for c in row.index
                    if c.startswith("avg_perf/gpu_util_percent")]
        gpu_vals = [row[c] for c in gpu_cols if pd.notna(row[c])]
        out[arm] = {
            "total_s": row.get("total_experiment_time_sec"),
            "ram_pct": row.get("avg_perf/ram_util_percent"),
            "gpu_pct": (sum(gpu_vals) / len(gpu_vals)) if gpu_vals else None,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="results-main10gb")
    args = ap.parse_args()
    root = Path(args.root)
    if not root.exists():
        print(f"FATAL: no such directory: {root}", file=sys.stderr)
        return 1

    rows = []
    for model in sorted(MODEL_LABELS):
        d = root / model
        if not d.exists():
            continue
        rows.append(cell(root, model))

    if not rows:
        print(f"no per-model result dirs under {root}", file=sys.stderr)
        return 1

    print(f"{'Model':14s} {'baseline_s':>12} {'shm_s':>10} {'runtime_saved':>14} "
          f"{'baseline_ram':>13} {'shm_ram':>8} {'ram_saved':>10} "
          f"{'baseline_gpu':>13} {'shm_gpu':>8} {'gpu_improved':>13}")
    for r in rows:
        b, s = r.get("baseline"), r.get("shm")
        if b is None and s is None:
            print(f"{r['model']:14s}  both OOM / not yet run"); continue
        if b is None:
            print(f"{r['model']:14s}  baseline OOM -- SHM total_s={s['total_s']}"
                  f" ram={s['ram_pct']} gpu={s['gpu_pct']}"); continue
        if s is None:
            print(f"{r['model']:14s}  SHM not yet run -- baseline total_s={b['total_s']}"); continue
        rt = (b["total_s"] - s["total_s"]) / b["total_s"] * 100
        ram = (b["ram_pct"] - s["ram_pct"]) / b["ram_pct"] * 100 if b["ram_pct"] else float("nan")
        gpu = (s["gpu_pct"] - b["gpu_pct"]) / b["gpu_pct"] * 100 if b["gpu_pct"] else float("nan")
        print(f"{r['model']:14s} {b['total_s']:12.0f} {s['total_s']:10.0f} {rt:13.1f}% "
              f"{b['ram_pct']:13.1f} {s['ram_pct']:8.1f} {ram:9.1f}% "
              f"{b['gpu_pct']:13.2f} {s['gpu_pct']:8.2f} {gpu:12.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
