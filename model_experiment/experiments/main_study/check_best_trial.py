"""Check whether baseline and SHM pick the same "best" HPO trial per model.

Both arms are run with the same --seed, so they draw the identical multiset
of trial hyperparameter configs (dispatch order may still differ). This
checks whether that shared seed also produces the same *result*: does the
trial with the lowest final_loss have the same hyperparameter config in both
arms? If SHM's zero-copy data path silently corrupted or reordered data,
training could diverge without ever showing up in a runtime-only comparison.

final_loss is NOT comparable across models (GluonTS: best epoch-level
train_loss via PL's ModelCheckpoint callback; Chronos-2: last logged HF
Trainer step loss; TimesFM: last training-batch loss) -- this script only
ever compares a model's own baseline arm against its own SHM arm.

Trial matching (_config_columns/_trial_multiset) is the same logic as
ordering_study/verify_pair.py, copied rather than imported since the two
studies aren't set up as packages of each other and it's ~15 lines.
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


def _config_columns(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.columns if c.startswith("config/")
                  and c != "config/log_sys_usage")


def _trial_multiset(df: pd.DataFrame) -> list[tuple]:
    # Values are repr()'d, not stored raw: some models (chronos2, timesfm)
    # leave unused config fields (covariate_cols, freq, target_column) as
    # NaN, and NaN != NaN under both `==` and tuple/dict equality -- an
    # identical pair of configs would otherwise always compare unequal.
    # repr() is deterministic and doesn't change any *true* inequality.
    cols = _config_columns(df)
    rows = [tuple((c, repr(df.iloc[i][c])) for c in cols) for i in range(len(df))]
    return sorted(rows)


def check_model(root: Path, model: str) -> dict:
    d = root / model
    out = {"model": MODEL_LABELS.get(model, model)}
    base_f, shm_f = d / "baseline.csv", d / "shm.csv"
    if not base_f.exists() or not shm_f.exists():
        out["status"] = "MISSING"
        out["detail"] = f"baseline.csv or shm.csv not found under {d}"
        return out

    base = pd.read_csv(base_f)
    shm = pd.read_csv(shm_f)

    for name, df in (("baseline", base), ("shm", shm)):
        if "failed" in df.columns:
            df.drop(df.index[df["failed"] == 1], inplace=True)
        if "final_loss" not in df.columns:
            out["status"] = "NO_METRIC"
            out["detail"] = f"{name}.csv has no final_loss column"
            return out
        df.dropna(subset=["final_loss"], inplace=True)

    if base.empty or shm.empty:
        out["status"] = "NO_TRIALS"
        out["detail"] = f"baseline={len(base)} shm={len(shm)} rows after filtering"
        return out

    bm, sm = _trial_multiset(base), _trial_multiset(shm)
    out["config_match"] = "PASS" if bm == sm else "FAIL"
    out["n_baseline"] = len(base)
    out["n_shm"] = len(shm)

    base_best = base.loc[base["final_loss"].idxmin()]
    shm_best = shm.loc[shm["final_loss"].idxmin()]
    cols = _config_columns(base)
    base_cfg = {c: base_best[c] for c in cols}
    shm_cfg = {c: shm_best[c] for c in cols}
    # Same NaN issue as _trial_multiset: compare via repr(), not raw values.
    base_cfg_cmp = {c: repr(v) for c, v in base_cfg.items()}
    shm_cfg_cmp = {c: repr(v) for c, v in shm_cfg.items()}

    out["status"] = "PASS" if base_cfg_cmp == shm_cfg_cmp else "FAIL"
    out["base_loss"] = float(base_best["final_loss"])
    out["shm_loss"] = float(shm_best["final_loss"])
    out["base_cfg"] = base_cfg
    out["shm_cfg"] = shm_cfg
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="results-main1gb-check")
    args = ap.parse_args()
    root = Path(args.root)
    if not root.exists():
        print(f"FATAL: no such directory: {root}", file=sys.stderr)
        return 1

    any_fail = False
    print(f"{'Model':12s} {'status':10s} {'trials(b/s)':>12} "
          f"{'config_match':>13} {'best_loss(b)':>13} {'best_loss(s)':>13}")
    for model in sorted(MODEL_LABELS):
        r = check_model(root, model)
        status = r["status"]
        if status not in ("PASS",):
            any_fail = True
        if status in ("MISSING", "NO_METRIC", "NO_TRIALS"):
            print(f"{r['model']:12s} {status:10s} {r['detail']}")
            continue
        print(f"{r['model']:12s} {status:10s} "
              f"{r['n_baseline']:>5d}/{r['n_shm']:<5d} {r['config_match']:>13s} "
              f"{r['base_loss']:13.5f} {r['shm_loss']:13.5f}")
        if status == "FAIL":
            print(f"    baseline best config: {r['base_cfg']}")
            print(f"    shm best config:      {r['shm_cfg']}")

    print()
    print("status: PASS = same hyperparameter config wins in both arms.")
    print("        A FAIL with near-identical loss values is expected GPU/cuDNN")
    print("        noise (no RNG seeding beyond the Ray Tune sampler exists in")
    print("        model_experiment/models/*.py), not evidence of an SHM data bug.")
    print("        A FAIL with a large loss gap between arms warrants a closer look.")
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
