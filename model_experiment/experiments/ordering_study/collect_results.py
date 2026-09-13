"""Aggregate every ordering-study cell into one table.

Walks RESULT_ROOT for <root>/g<G>/n<N>_c<C>/seed<S>_rep<R>/{baseline,ordered}.csv
plus their summary_*.csv siblings, and emits a tidy CSV with one row per arm and
a pivoted comparison keyed on (groups, nodes).

Rows whose verification failed are flagged rather than silently averaged in.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

CELL = re.compile(r"g(?P<groups>\d+)/n(?P<nodes>\d+)_c(?P<conc>\d+)/"
                  r"seed(?P<seed>\d+)_rep(?P<rep>\d+)$")


def _total_seconds(summary: Path):
    if not summary.exists():
        return float("nan")
    df = pd.read_csv(summary)
    for col in ("total_experiment_time_sec", "total_experiment_time_s"):
        if col in df.columns:
            return float(pd.to_numeric(df[col], errors="coerce").iloc[0])
    return float("nan")


def _mean(df, col):
    return float(pd.to_numeric(df[col], errors="coerce").mean()) if col in df else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results-ordering")
    ap.add_argument("--out", default="ordering_study_summary.csv")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"No such results root: {root}")
        return 2

    rows = []
    for arm_csv in sorted(root.glob("g*/n*_c*/seed*_rep*/*.csv")):
        arm = arm_csv.stem
        if arm not in ("baseline", "ordered", "shm_only"):
            continue
        m = CELL.search(arm_csv.parent.as_posix())
        if not m:
            continue
        df = pd.read_csv(arm_csv)
        if arm == "baseline":
            reports = list(arm_csv.parent.glob("verification_baseline_vs_*.txt"))
        else:
            reports = [arm_csv.parent / f"verification_baseline_vs_{arm}.txt"]
        reports = [r for r in reports if r.exists()]
        if not reports:
            verdict = "missing"
        elif all("RESULT: PASSED" in r.read_text() for r in reports):
            verdict = "PASSED"
        else:
            verdict = "FAILED"
        rows.append({
            **{k: int(v) for k, v in m.groupdict().items()},
            "arm": arm,
            "trials": len(df),
            "total_experiment_time_s": _total_seconds(
                arm_csv.parent / f"summary_{arm_csv.name}"),
            "mean_load_dataset_time_s": _mean(df, "load_dataset_time_s"),
            "mean_train_model_time_s": _mean(df, "train_model_time_s"),
            "cache_misses": int((pd.to_numeric(
                df.get("ray_cache_hit", pd.Series(dtype=float)),
                errors="coerce") == 0).sum()) if "ray_cache_hit" in df else -1,
            "verification": verdict,
        })

    if not rows:
        print(f"No result files found under {root}")
        return 1

    tidy = pd.DataFrame(rows).sort_values(
        ["groups", "nodes", "seed", "rep", "arm"]).reset_index(drop=True)
    tidy.to_csv(args.out, index=False)
    print(f"Wrote {args.out}  ({len(tidy)} arm-rows)")

    bad = tidy[tidy.verification != "PASSED"]
    if len(bad):
        print(f"\n!! {len(bad)} arm-row(s) did not pass verification - "
              f"exclude before drawing conclusions:")
        print(bad[["groups", "nodes", "seed", "rep", "arm", "verification"]]
              .to_string(index=False))

    ok = tidy[tidy.verification == "PASSED"]
    if not len(ok):
        return 0

    piv = ok.pivot_table(index=["groups", "nodes"], columns="arm",
                         values="total_experiment_time_s", aggfunc="mean")
    if "baseline" in piv.columns:
        for arm in ("shm_only", "ordered"):
            if arm in piv.columns:
                piv[f"{arm}_speedup_x"] = piv["baseline"] / piv[arm]
        print("\nEnd-to-end wall-clock (s), mean over passing reps:")
        print(piv.round(2).to_string())
        if {"shm_only", "ordered"}.issubset(piv.columns):
            print("\nATTRIBUTION: shm_only_speedup_x is what shared caching alone")
            print("buys. The gap from there up to ordered_speedup_x is ordering's")
            print("own contribution.")
        elif "ordered" in piv.columns:
            print("\nCAUTION: 'baseline' has no shared cache, so ordered_speedup_x")
            print("bundles shared caching AND grouped dispatch. It does NOT isolate")
            print("the benefit of trial grouping. Add the 'shm_only' arm")
            print("(ARMS=\"baseline shm_only ordered\") to separate the two.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
