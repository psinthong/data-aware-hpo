"""Verify a matched baseline/ordered pair and quantify the grouping effect.

Checks, in order:

1. TRIAL-SET EQUIVALENCE - both arms must have drawn the identical multiset of
   trial configurations. This is the control the seeding exists to provide; if
   it fails the pair is not comparable and the run should be discarded.
2. CACHE COLDNESS - each arm's earliest trial must record ray_cache_hit == 0.
   A warm start means the arm inherited the other arm's cache and its
   load timings are meaningless.
3. GROUPING QUALITY - the mechanism ordering actually manipulates:
     - group transitions in dispatch order (ideal = n_groups - 1)
     - peak and time-weighted mean number of distinct groups running
       concurrently, reconstructed from per-trial [start, end] intervals.
4. OUTCOME - wall-clock and load-time comparison.

Exit code is non-zero if check 1 or 2 fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def _config_columns(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.columns if c.startswith("config/")
                  and c != "config/log_sys_usage")


def _trial_multiset(df: pd.DataFrame) -> list[tuple]:
    cols = _config_columns(df)
    rows = [tuple((c, df.iloc[i][c]) for c in cols) for i in range(len(df))]
    return sorted(rows, key=repr)


def _intervals(df: pd.DataFrame, group_col: str):
    """Reconstruct (start, end, group) per trial.

    Each trial reports once, at completion, so `timestamp` is its end time and
    `time_total_s` its duration.
    """
    if "timestamp" not in df.columns or "time_total_s" not in df.columns:
        return None
    end = pd.to_numeric(df["timestamp"], errors="coerce")
    dur = pd.to_numeric(df["time_total_s"], errors="coerce")
    if end.isna().all() or dur.isna().all():
        return None
    out = pd.DataFrame({"end": end, "start": end - dur, "group": df[group_col]})
    return out.dropna().sort_values("start").reset_index(drop=True)


def _concurrency_profile(iv: pd.DataFrame):
    """Peak and time-weighted mean distinct groups live, via a sweep line."""
    events = []
    for _, r in iv.iterrows():
        events.append((r["start"], 1, r["group"]))
        events.append((r["end"], -1, r["group"]))
    events.sort(key=lambda e: (e[0], -e[1]))

    live: dict = {}
    peak = 0
    weighted = 0.0
    span = 0.0
    prev_t = events[0][0] if events else 0.0
    for t, delta, g in events:
        dt = t - prev_t
        if dt > 0:
            n = len(live)
            weighted += n * dt
            span += dt
            peak = max(peak, n)
        live[g] = live.get(g, 0) + delta
        if live[g] <= 0:
            live.pop(g, None)
        peak = max(peak, len(live))
        prev_t = t
    return peak, (weighted / span if span > 0 else float("nan"))


def _transitions(iv: pd.DataFrame) -> int:
    seq = list(iv["group"])
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)


def _fmt(sec) -> str:
    try:
        sec = float(sec)
    except (TypeError, ValueError):
        return "n/a"
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--ordered", required=True)
    ap.add_argument("--group-key", default="freq")
    ap.add_argument("--label-a", default="baseline")
    ap.add_argument("--label-b", default="ordered")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    lines: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    for p in (args.baseline, args.ordered):
        if not Path(p).exists():
            print(f"ERROR: missing results file: {p}", file=sys.stderr)
            return 2

    base = pd.read_csv(args.baseline)
    order = pd.read_csv(args.ordered)
    LA, LB = args.label_a, args.label_b
    gcol = f"config/{args.group_key}"
    failures: list[str] = []

    say("=" * 68)
    say("ORDERING STUDY - PAIR VERIFICATION")
    say("=" * 68)
    say(f"{LA:9}: {args.baseline}  ({len(base)} trials)")
    say(f"{LB:9}: {args.ordered}  ({len(order)} trials)")
    say()

    # -- 1. trial-set equivalence -------------------------------------------
    say("[1] TRIAL-SET EQUIVALENCE")
    if len(base) != len(order):
        failures.append(f"trial counts differ: {len(base)} vs {len(order)}")
        say(f"    FAIL - trial counts differ: {len(base)} vs {len(order)}")
    else:
        bm, om = _trial_multiset(base), _trial_multiset(order)
        if bm == om:
            say(f"    PASS - identical multiset over {len(_config_columns(base))} "
                f"config fields, {len(base)} trials")
        else:
            failures.append("trial multisets differ")
            say("    FAIL - trial multisets differ; the arms are NOT comparable.")
            only_b = [t for t in bm if t not in om][:3]
            only_o = [t for t in om if t not in bm][:3]
            for t in only_b:
                say(f"        {LA}-only: {dict(t)}")
            for t in only_o:
                say(f"        {LB}-only: {dict(t)}")
    say()

    # -- 2. cache coldness ---------------------------------------------------
    say("[2] CACHE COLDNESS (each arm must start cold)")
    for name, df in ((LA, base), (LB, order)):
        if "ray_cache_hit" not in df.columns:
            say(f"    {name:9} SKIP - no shared cache in this arm (no --use_shm); "
                f"nothing to keep cold")
            continue
        iv = _intervals(df, gcol) if gcol in df.columns else None
        if iv is not None and "timestamp" in df.columns:
            first_idx = pd.to_numeric(df["timestamp"], errors="coerce").sub(
                pd.to_numeric(df["time_total_s"], errors="coerce")).idxmin()
        else:
            first_idx = df.index[0]
        hit = df.loc[first_idx, "ray_cache_hit"]
        misses = int((pd.to_numeric(df["ray_cache_hit"], errors="coerce") == 0).sum())
        if float(hit) == 0.0:
            say(f"    {name:8} PASS - first trial was a cache miss "
                f"({misses} misses total; expect ~n_groups)")
        else:
            failures.append(f"{name} started warm")
            say(f"    {name:8} FAIL - first trial hit a warm cache "
                f"(ray_cache_hit={hit}); load times are not trustworthy.")
    say()

    # -- 3. grouping quality -------------------------------------------------
    say("[3] GROUPING QUALITY")
    if gcol not in base.columns:
        say(f"    SKIP - no {gcol} column")
    else:
        n_groups = base[gcol].nunique()
        say(f"    data groups present: {n_groups}  ({sorted(base[gcol].unique())})")
        say(f"    {'arm':9} {'transitions':>12} {'ideal':>6} "
            f"{'peak live':>10} {'mean live':>10}")
        for name, df in ((LA, base), (LB, order)):
            iv = _intervals(df, gcol)
            if iv is None or iv.empty:
                say(f"    {name:9} n/a - no usable timestamp/time_total_s")
                continue
            tr = _transitions(iv)
            peak, mean = _concurrency_profile(iv)
            say(f"    {name:9} {tr:>12} {n_groups - 1:>6} {peak:>10} {mean:>10.2f}")
        say()
        say("    'transitions' counts group changes in dispatch order; ordering")
        say("    should drive it to n_groups-1. 'live' counts distinct groups")
        say("    running concurrently - the quantity ordering actually bounds,")
        say("    and therefore the mechanism-level evidence for the claim.")
    say()

    # -- 4. outcome ----------------------------------------------------------
    say("[4] OUTCOME")
    def total(df):
        return pd.to_numeric(df.get("time_total_s"), errors="coerce").sum()
    def mean_of(df, col):
        return pd.to_numeric(df.get(col), errors="coerce").mean()

    say(f"    {'metric':28} {LA:>12} {LB:>12} {'delta':>10}")
    for label, col in (("mean load_dataset_time_s", "load_dataset_time_s"),
                       ("mean train_model_time_s", "train_model_time_s"),
                       ("mean ray_get_time_s", "ray_get_time_s"),
                       ("mean ray_put_time_s", "ray_put_time_s")):
        b, o = mean_of(base, col), mean_of(order, col)
        if pd.isna(b) and pd.isna(o):
            continue
        delta = "" if (pd.isna(b) or pd.isna(o)) else f"{o - b:+.2f}"
        say(f"    {label:28} {b:>12.2f} {o:>12.2f} {delta:>10}")
    say(f"    {'sum trial time (s)':28} {total(base):>12.0f} "
        f"{total(order):>12.0f} {total(order) - total(base):>+10.0f}")
    say()
    say("    NOTE: end-to-end wall-clock is in the companion summary_*.csv")
    say("    (total_experiment_time_sec); the per-trial sums above exclude")
    say("    launcher and cluster-attach overhead.")
    say()

    say("=" * 68)
    if failures:
        say(f"RESULT: FAILED ({len(failures)}) - " + "; ".join(failures))
    else:
        say("RESULT: PASSED - arms are matched and comparable.")
    say("=" * 68)

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text("\n".join(lines) + "\n")
        print(f"\n[verify_pair] Report written to {args.report}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
