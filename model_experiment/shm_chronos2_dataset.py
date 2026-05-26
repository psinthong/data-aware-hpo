"""
SHM helpers for the Chronos-2 fine-tuning experiment.

Chronos-2's ``pipeline.fit(inputs=...)`` consumes a list-of-dict shape rather
than iterating a GluonTS dataset, so we do not need a ``ShmGluonTSDataset``
subclass. Instead we reuse the standard ``preprocess_to_shm`` / ``ShmRefs``
machinery from ``shm_gluonts_dataset.py`` (one ``ray.put`` per CSV) and provide
a tiny adapter that ``ray.get``s the read-only mmap views once per trial and
slices them into the per-series dict shape chronos expects.

Module-level so ``DataCacheActor.get_or_load_shm.remote(..., loader_fn, ...)``
can ship a reference to ``load_csv_to_chronos2_shm`` to the actor process.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import ray

from shm_gluonts_dataset import ShmRefs, preprocess_to_shm

logger = logging.getLogger(__name__)


def load_csv_to_chronos2_shm(
    data_path: str,
    *,
    target_column: Optional[str] = None,
    covariate_cols: Optional[List[str]] = None,
    date_column: str = "date",
    freq: Optional[str] = None,
    normalize: bool = False,
    fill_nan: bool = True,
    apply_resample: bool = False,
    start: Optional[str] = None,
    **_: Any,
) -> ShmRefs:
    """Load a CSV and stage it as a single-series Chronos-2 input in SHM.

    Treats the whole CSV as one time series: ``target_column`` is the target,
    every other (non-date) column is a past covariate. This mirrors the
    semantics of ``Chronos2Experiment.load_data``.

    Default ``normalize=False`` — Chronos-2 does instance normalization
    internally; pre-normalizing would distort the input distribution it
    expects.
    """
    logger.info("Loading CSV for chronos2 SHM from %s", data_path)
    df = pd.read_csv(data_path, parse_dates=[date_column])
    df.set_index(date_column, inplace=True)

    dup_count = df.index.duplicated().sum()
    if dup_count > 0:
        logger.info("Removing %d duplicate timestamps", dup_count)
        df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index()

    if apply_resample and freq:
        df = df.resample(freq).mean()

    if not target_column or target_column not in df.columns:
        target_column = df.columns[-1]

    if covariate_cols is None:
        covariate_cols = [c for c in df.columns if c != target_column]
    else:
        covariate_cols = [c for c in covariate_cols if c in df.columns and c != target_column]

    T = len(df)
    raw_target = df[target_column].to_numpy(dtype=np.float64, copy=True).reshape(1, T)

    feat_dyn = None
    if covariate_cols:
        cov_arr = df[covariate_cols].to_numpy(dtype=np.float64, copy=True).T
        feat_dyn = cov_arr.reshape(1, len(covariate_cols), T)

    if start is None:
        start = str(df.index[0])

    return preprocess_to_shm(
        raw_target=raw_target,
        freq=freq or "1h",
        start=start,
        feat_dynamic_real=feat_dyn,
        normalize=normalize,
        fill_nan=fill_nan,
    )


def shm_refs_to_chronos2_inputs(
    refs: ShmRefs,
    covariate_cols: List[str],
) -> Tuple[List[Dict[str, Any]], float]:
    """Slice a single-series ``ShmRefs`` into chronos's list-of-dict shape.

    Returns ``(inputs, ray_get_time_s)``. Asserts the resulting target view is
    read-only (zero-copy invariant) and never copies the underlying arrays.
    """
    get_start = time.perf_counter()
    target = ray.get(refs.target_ref)  # (1, T) read-only mmap view

    assert not target.flags.writeable, (
        "target array is writable — ray.get() did not return a zero-copy "
        "view. Ensure ray.put() received a NumPy array, not a Python object."
    )

    feat_dyn = None
    if refs.feat_dynamic_real_ref is not None:
        feat_dyn = ray.get(refs.feat_dynamic_real_ref)  # (1, n_cov, T)
    ray_get_time_s = time.perf_counter() - get_start

    past_covariates: Dict[str, np.ndarray] = {}
    if feat_dyn is not None:
        for j, col in enumerate(covariate_cols):
            past_covariates[col] = feat_dyn[0, j]

    inputs: List[Dict[str, Any]] = [{
        "target": target[0],
        "past_covariates": past_covariates,
    }]
    return inputs, ray_get_time_s
