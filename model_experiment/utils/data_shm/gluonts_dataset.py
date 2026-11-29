"""
Ray Shared-Memory GluonTS Dataset
=================================
A custom GluonTS-compatible dataset that stores all time series data in Ray's
object store (Plasma / /dev/shm) as NumPy arrays, ensuring zero-copy reads
for workers on the same node.

Design goals:
  1. All large data lives in Ray's object store as np.float32 arrays.
  2. ray.get() returns read-only mmap views — no serialization, no copy.
  3. The dataset satisfies GluonTS's Dataset protocol (__iter__, __len__)
     and yields standard DataEntry dicts that plug into any GluonTS PyTorch
     estimator (DLinear, PatchTST, TiDE, DeepAR, etc.).
  4. Preprocessing is a separate function that runs *before* dataset
     construction and puts only zero-copy-compatible objects into SHM.

Usage:
    refs = preprocess_to_shm(raw_data, freq="1h")
    dataset = ShmGluonTSDataset(refs)
    estimator = PatchTSTEstimator(prediction_length=24, freq="1h", ...)
    predictor = estimator.train(dataset)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import ray
from gluonts.transform import MapTransformation, SimpleTransformation

# ---------------------------------------------------------------------------
# GluonTS type aliases (mirrors gluonts.dataset)
# ---------------------------------------------------------------------------
DataEntry = Dict[str, Any]

logger = logging.getLogger(__name__)


# ===========================================================================
# 0. Custom Transform — reuses precomputed observed masks
# ===========================================================================
class ShmSafeObservedValuesIndicator(SimpleTransformation):
    """
    Drop-in replacement for gluonts.transform.AddObservedValuesIndicator that
    reuses the observed mask emitted by ShmGluonTSDataset.

    preprocess_to_shm() already computes the observed mask and, by default,
    imputes all NaNs before storing the target in Ray's object store. In that
    normal path this transform leaves the read-only SHM target untouched and
    avoids allocating a second full-length observed mask.

    If it is used with data that still contains NaNs, it copies the target only
    in that exceptional path before imputing, so GluonTS does not train on NaN
    targets or mutate read-only Ray buffers.

    Why not just copy the target in __iter__?
        Because AddObservedValuesIndicator runs on the FULL series (T
        timesteps), not the windowed slice (context_length timesteps).
        Copying the full series would waste memory proportional to T,
        while the only unavoidable copy is at batchify time on a small
        window of context_length.  For large T (e.g. 5-min freq over
        a year = 105,120 timesteps × 10,000 series), this difference
        is 548x — 3.9 GB wasted vs 24 KB per batch.
    """

    def __init__(
        self,
        target_field: str = "target",
        output_field: str = "observed_values",
        dummy_value: float = 0.0,
    ):
        self.target_field = target_field
        self.output_field = output_field
        self.dummy_value = dummy_value

    def transform(self, data: DataEntry) -> DataEntry:
        target = data[self.target_field]
        nan_entries = np.isnan(target)

        if self.output_field not in data:
            data[self.output_field] = (~nan_entries).astype(np.float32)

        # Keep the zero-copy path for pre-imputed SHM arrays. If a caller uses
        # this transform on data that still contains NaNs, copy only then so
        # GluonTS does not train on NaN targets or write into read-only arrays.
        if nan_entries.any():
            target = target.copy()
            target[nan_entries] = self.dummy_value
            data[self.target_field] = target

        return data


class SharedTimeFeatures(MapTransformation):
    """
    Drop-in replacement for gluonts.transform.AddTimeFeatures that hands every
    series the same precomputed, read-only time-feature array.

    Every series in a ShmGluonTSDataset shares one start and one length, so
    its calendar features are identical across series -- yet AddTimeFeatures
    builds a fresh (num_features, T) array per series, and with
    train_model(cache_data=True) a trial keeps all of them alive. For TiDE on
    the 40 GB file (862 series x 5.5M steps x 7 features) that is ~130 GB per
    trial. Here the array is built once per dataset (put_time_features),
    stored in Ray's object store, and shared zero-copy by every series and
    every trial.

    Any entry the shared array was not built for (other length or start,
    e.g. prediction with pred_length appended) falls through to the original
    AddTimeFeatures, so the values are always exactly what TiDE would compute.
    """

    def __init__(self, add_time_features, shared: np.ndarray, start) -> None:
        self.original = add_time_features
        self.shared = shared
        self.start = start

    def map_transform(self, data: DataEntry, is_train: bool) -> DataEntry:
        o = self.original
        if (
            is_train
            and data[o.target_field].shape[-1] == self.shared.shape[-1]
            and data[o.start_field] == self.start
        ):
            data[o.output_field] = self.shared
            return data
        return o.map_transform(data, is_train)


def build_time_features(add_time_features, start, n_timesteps: int) -> np.ndarray:
    """Run GluonTS's own AddTimeFeatures once, at training length."""
    o = add_time_features
    entry = {o.start_field: start, o.target_field: np.empty(n_timesteps, dtype=np.float32)}
    return o.map_transform(entry, is_train=True)[o.output_field]


def put_time_features(add_time_features, start, n_timesteps: int) -> ray.ObjectRef:
    """DataCacheActor builder (see get_or_attach): one shared copy per dataset."""
    return ray.put(build_time_features(add_time_features, start, n_timesteps))


# ===========================================================================
# 1. Preprocessed arrays — shared by regular and SHM datasets
# ===========================================================================
@dataclass(frozen=True)
class PreprocessedArrays:
    """
    Fully preprocessed GluonTS-ready arrays kept in local process memory.

    This is the common representation used by both regular and SHM training
    modes. Regular mode wraps these arrays directly; SHM mode puts the same
    arrays into Ray's object store.
    """

    target: np.ndarray
    feat_dynamic_real: Optional[np.ndarray]
    feat_static_real: Optional[np.ndarray]
    feat_static_cat: Optional[np.ndarray]
    observed: Optional[np.ndarray]
    starts: List[pd.Period]
    item_ids: List[str]
    freq: str
    n_series: int
    n_timesteps: int


@dataclass(frozen=True)
class ShmRefs:
    """
    Immutable container holding Ray ObjectRefs for every array that was
    placed into shared memory by `preprocess_to_shm`.

    All referenced arrays are np.float32 (or np.int32 for categoricals),
    which guarantees zero-copy on `ray.get()`.

    Attributes
    ----------
    target_ref : ray.ObjectRef
        Shape (n, T).  The main target time series for each sample.
    feat_dynamic_real_ref : ray.ObjectRef | None
        Shape (n, num_feat, T).  Time-varying real-valued covariates.
    feat_static_real_ref : ray.ObjectRef | None
        Shape (n, num_static_real).  Static real-valued features per series.
    feat_static_cat_ref : ray.ObjectRef | None
        Shape (n, num_static_cat).  Static categorical features (int32).
    observed_ref : ray.ObjectRef | None
        Shape (n, T).  Binary mask: 1.0 = observed, 0.0 = imputed/missing.
    starts : list[pd.Period]
        Per-series start period.  Small metadata — kept in Python, not SHM.
    item_ids : list[str]
        Per-series identifier.
    freq : str
        Pandas frequency string (e.g. "1h", "D", "15min").
    """

    target_ref: ray.ObjectRef
    feat_dynamic_real_ref: Optional[ray.ObjectRef]
    feat_static_real_ref: Optional[ray.ObjectRef]
    feat_static_cat_ref: Optional[ray.ObjectRef]
    observed_ref: Optional[ray.ObjectRef]
    starts: List[pd.Period]
    item_ids: List[str]
    freq: str
    n_series: int
    n_timesteps: int
    ray_put_time_s: float = 0.0


# ===========================================================================
# 2. Preprocessing — shared by regular and SHM loaders
# ===========================================================================
def preprocess_arrays(
    raw_target: np.ndarray,
    freq: str = "1h",
    start: str = "2020-01-01",
    feat_dynamic_real: Optional[np.ndarray] = None,
    feat_static_real: Optional[np.ndarray] = None,
    feat_static_cat: Optional[np.ndarray] = None,
    normalize: bool = True,
    fill_nan: bool = True,
) -> PreprocessedArrays:
    """
    Preprocess raw time series data into GluonTS-ready arrays.

    This function:
      1. Validates shapes and dtypes.
      2. Optionally fills NaNs (forward-fill then zero).
      3. Optionally z-score normalises per series.
      4. Casts everything to float32 (int32 for categoricals).
      5. Returns arrays plus lightweight metadata.

    Parameters
    ----------
    raw_target : np.ndarray
        Shape (n, T).  Raw target values.
    freq : str
        Pandas frequency string.
    start : str
        ISO date string for the start of all series.
    feat_dynamic_real : np.ndarray | None
        Shape (n, num_feat, T).  Covariates aligned with the target.
    feat_static_real : np.ndarray | None
        Shape (n, num_static_real).
    feat_static_cat : np.ndarray | None
        Shape (n, num_static_cat).  Integer category codes.
    normalize : bool
        If True, z-score normalize each target series.
    fill_nan : bool
        If True, replace NaNs before storing.

    Returns
    -------
    PreprocessedArrays
        Arrays and metadata shared by regular and SHM datasets.
    """
    n, T = raw_target.shape
    logger.info("Preprocessing %d series × %d timesteps", n, T)

    # --- build observed mask before imputation ----
    observed = (~np.isnan(raw_target)).astype(np.float32)

    # --- imputation ----
    target = raw_target.copy()  # never mutate caller's array
    if fill_nan:
        # forward fill along time axis, then fill remaining with 0
        for i in range(n):
            mask = np.isnan(target[i])
            if mask.any():
                idx = np.where(~mask, np.arange(T), 0)
                np.maximum.accumulate(idx, out=idx)
                target[i] = target[i][idx]
                target[i][np.isnan(target[i])] = 0.0

    # --- normalization (per-series z-score) ----
    if normalize:
        mu = target.mean(axis=1, keepdims=True)
        sigma = target.std(axis=1, keepdims=True)
        sigma[sigma < 1e-8] = 1.0  # guard against constant series
        target = (target - mu) / sigma

    # --- cast to float32 for zero-copy compatibility ----
    target = target.astype(np.float32, copy=False)
    feat_dyn = None
    if feat_dynamic_real is not None:
        assert feat_dynamic_real.shape[0] == n
        assert feat_dynamic_real.shape[2] == T
        feat_dyn = feat_dynamic_real.astype(np.float32, copy=False)

    feat_sr = None
    if feat_static_real is not None:
        assert feat_static_real.shape[0] == n
        feat_sr = feat_static_real.astype(np.float32, copy=False)

    feat_sc = None
    if feat_static_cat is not None:
        assert feat_static_cat.shape[0] == n
        feat_sc = feat_static_cat.astype(np.int32, copy=False)

    # --- lightweight metadata (not worth putting in SHM) ----
    period_start = pd.Period(start, freq=freq)
    starts = [period_start] * n
    item_ids = [f"ts_{i}" for i in range(n)]

    return PreprocessedArrays(
        target=target,
        feat_dynamic_real=feat_dyn,
        feat_static_real=feat_sr,
        feat_static_cat=feat_sc,
        observed=observed,
        starts=starts,
        item_ids=item_ids,
        freq=freq,
        n_series=n,
        n_timesteps=T,
    )


def preprocess_to_shm(
    raw_target: np.ndarray,
    freq: str = "1h",
    start: str = "2020-01-01",
    feat_dynamic_real: Optional[np.ndarray] = None,
    feat_static_real: Optional[np.ndarray] = None,
    feat_static_cat: Optional[np.ndarray] = None,
    normalize: bool = True,
    fill_nan: bool = True,
) -> ShmRefs:
    """
    Preprocess raw time series data and store zero-copy arrays in Ray SHM.
    """
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)

    arrays = preprocess_arrays(
        raw_target=raw_target,
        freq=freq,
        start=start,
        feat_dynamic_real=feat_dynamic_real,
        feat_static_real=feat_static_real,
        feat_static_cat=feat_static_cat,
        normalize=normalize,
        fill_nan=fill_nan,
    )

    # --- ray.put() — each call places the array in /dev/shm ----
    put_start = time.perf_counter()
    target_ref = ray.put(arrays.target)
    observed_ref = ray.put(arrays.observed) if arrays.observed is not None else None
    feat_dyn_ref = (
        ray.put(arrays.feat_dynamic_real)
        if arrays.feat_dynamic_real is not None
        else None
    )
    feat_sr_ref = (
        ray.put(arrays.feat_static_real)
        if arrays.feat_static_real is not None
        else None
    )
    feat_sc_ref = (
        ray.put(arrays.feat_static_cat)
        if arrays.feat_static_cat is not None
        else None
    )
    ray_put_time_s = time.perf_counter() - put_start

    refs = ShmRefs(
        target_ref=target_ref,
        feat_dynamic_real_ref=feat_dyn_ref,
        feat_static_real_ref=feat_sr_ref,
        feat_static_cat_ref=feat_sc_ref,
        observed_ref=observed_ref,
        starts=arrays.starts,
        item_ids=arrays.item_ids,
        freq=arrays.freq,
        n_series=arrays.n_series,
        n_timesteps=arrays.n_timesteps,
        ray_put_time_s=ray_put_time_s,
    )

    logger.info(
        "Stored in SHM — target: %s, feat_dyn: %s, feat_static_real: %s, ray_put_time_s: %.6f",
        arrays.target.shape,
        arrays.feat_dynamic_real.shape if arrays.feat_dynamic_real is not None else None,
        arrays.feat_static_real.shape if arrays.feat_static_real is not None else None,
        ray_put_time_s,
    )
    return refs


# ===========================================================================
# 3. Custom GluonTS Dataset backed by Ray SHM
# ===========================================================================
class ShmGluonTSDataset:
    """
    A GluonTS-compatible Dataset that reads arrays from Ray's shared-memory
    object store with zero-copy semantics.

    Satisfies the GluonTS Dataset protocol:
        - __iter__() → Iterator[DataEntry]
        - __len__() → int

    Each DataEntry is a dict with at minimum:
        "start"  : pd.Period
        "target" : np.ndarray of shape (T,) or (d, T)

    And optionally:
        "feat_dynamic_real" : np.ndarray of shape (num_feat, T)
        "feat_static_real"  : np.ndarray of shape (num_static_real,)
        "feat_static_cat"   : np.ndarray of shape (num_static_cat,)
        "observed_values"   : np.ndarray of shape (T,)
        "item_id"           : str

    Zero-copy guarantee
    -------------------
    ray.get() on a NumPy ObjectRef returns a *read-only* view backed by the
    mmap'd Plasma buffer.  We call ray.get() once (caching the full arrays)
    and then yield slices.  NumPy basic slicing (e.g. arr[i]) returns a view,
    not a copy, so the DataEntry arrays are still zero-copy all the way down.

    GluonTS's transform pipeline (InstanceSplitter, etc.) will eventually copy
    the slices when it creates training windows — that's expected and happens
    at batch time, not at dataset iteration time.
    """

    def __init__(self, refs: ShmRefs) -> None:
        self._refs = refs

        # Eagerly fetch the arrays from SHM into local mmap views.
        # This is a single ray.get() per array — O(1), zero-copy.
        get_start = time.perf_counter()
        self._target: np.ndarray = ray.get(refs.target_ref)  # (n, T)
        self._observed: Optional[np.ndarray] = (
            ray.get(refs.observed_ref) if refs.observed_ref is not None else None
        )
        self._feat_dyn: Optional[np.ndarray] = (
            ray.get(refs.feat_dynamic_real_ref)
            if refs.feat_dynamic_real_ref is not None
            else None
        )
        self._feat_sr: Optional[np.ndarray] = (
            ray.get(refs.feat_static_real_ref)
            if refs.feat_static_real_ref is not None
            else None
        )
        self._feat_sc: Optional[np.ndarray] = (
            ray.get(refs.feat_static_cat_ref)
            if refs.feat_static_cat_ref is not None
            else None
        )
        self.ray_get_time_s = time.perf_counter() - get_start

        # Verify arrays are read-only mmap views (zero-copy confirmation)
        assert not self._target.flags.writeable, (
            "target array is writable — ray.get() did not return a zero-copy "
            "view.  Ensure you ray.put() a NumPy array, not a Python object."
        )

    # ---- GluonTS Dataset protocol ----

    def __len__(self) -> int:
        return self._refs.n_series

    def __iter__(self) -> Iterator[DataEntry]:
        """
        Yield one DataEntry per time series.

        Each yield slices the mmap'd arrays with basic indexing (arr[i]),
        which returns a *view* — no data is copied.
        """
        for i in range(self._refs.n_series):
            entry: DataEntry = {
                "start": self._refs.starts[i],
                "target": self._target[i],        # view → zero-copy
                "item_id": self._refs.item_ids[i],
            }

            if self._observed is not None:
                entry["observed_values"] = self._observed[i]  # view

            if self._feat_dyn is not None:
                entry["feat_dynamic_real"] = self._feat_dyn[i]  # view

            if self._feat_sr is not None:
                entry["feat_static_real"] = self._feat_sr[i]  # view

            if self._feat_sc is not None:
                entry["feat_static_cat"] = self._feat_sc[i]  # view

            yield entry

    # ---- Integration helper ----

    @staticmethod
    def patch_estimator_transforms(estimator, shared_time_features=None) -> None:
        """
        Monkey-patch a GluonTS estimator so its transform chain uses
        ShmSafeObservedValuesIndicator instead of AddObservedValuesIndicator.

        With `shared_time_features=(array, start)` it also swaps
        AddTimeFeatures for SharedTimeFeatures and drops a VstackFeatures
        whose only input is its own output (np.vstack of one array is just a
        copy), so every series shares the one array.

        This lets the estimator reuse the observed_values mask already yielded
        by the SHM dataset instead of recomputing another full-series mask.

        Usage:
            estimator = PatchTSTEstimator(...)
            ShmGluonTSDataset.patch_estimator_transforms(estimator)
            predictor = estimator.train(dataset)

        How it works:
            GluonTS estimators have a create_transformation() method that
            returns a Chain of transforms including AddObservedValuesIndicator.
            We wrap it so the returned chain keeps observed_values through
            SelectFields and replaces AddObservedValuesIndicator with our SHM
            aware version.
        """
        original_create = estimator.create_transformation

        def patched_create():
            from gluonts.dataset.field_names import FieldName
            from gluonts.transform import (
                AddObservedValuesIndicator,
                AddTimeFeatures,
                Chain,
                SelectFields,
                VstackFeatures,
            )

            original_chain = original_create()

            # Walk the chain and replace AddObservedValuesIndicator
            if hasattr(original_chain, 'transformations'):
                new_transforms = []
                for t in original_chain.transformations:
                    if isinstance(t, SelectFields):
                        input_fields = list(t.input_fields)
                        if (
                            FieldName.TARGET in input_fields
                            and FieldName.OBSERVED_VALUES not in input_fields
                        ):
                            input_fields.append(FieldName.OBSERVED_VALUES)
                        new_transforms.append(
                            SelectFields(input_fields, allow_missing=t.allow_missing)
                        )
                    elif isinstance(t, AddObservedValuesIndicator):
                        dummy_value = getattr(
                            getattr(t, "imputation_method", None),
                            "dummy_value",
                            0.0,
                        )
                        new_transforms.append(
                            ShmSafeObservedValuesIndicator(
                                target_field=t.target_field,
                                output_field=t.output_field,
                                dummy_value=dummy_value,
                            )
                        )
                    elif shared_time_features is not None and isinstance(t, AddTimeFeatures):
                        new_transforms.append(SharedTimeFeatures(t, *shared_time_features))
                    elif (
                        shared_time_features is not None
                        and isinstance(t, VstackFeatures)
                        and list(t.input_fields) == [t.output_field]
                    ):
                        continue
                    else:
                        new_transforms.append(t)
                return Chain(new_transforms)
            return original_chain

        estimator.create_transformation = patched_create


# ===========================================================================
# 4. Regular GluonTS Dataset backed by the same preprocessed arrays
# ===========================================================================
class RegularGluonTSDataset:
    """
    A GluonTS-compatible Dataset for regular training mode.

    It uses the exact same preprocessing output as `ShmGluonTSDataset`, but
    keeps arrays in the worker process instead of using ray.put()/ray.get().
    This makes regular vs SHM experiments comparable while isolating the cost
    of Ray shared-memory caching.
    """

    def __init__(self, arrays: PreprocessedArrays) -> None:
        self._arrays = arrays
        self._target = arrays.target
        self._observed = arrays.observed
        self._feat_dyn = arrays.feat_dynamic_real
        self._feat_sr = arrays.feat_static_real
        self._feat_sc = arrays.feat_static_cat

    def __len__(self) -> int:
        return self._arrays.n_series

    def __iter__(self) -> Iterator[DataEntry]:
        for i in range(self._arrays.n_series):
            entry: DataEntry = {
                "start": self._arrays.starts[i],
                "target": self._target[i],
                "item_id": self._arrays.item_ids[i],
            }

            if self._observed is not None:
                entry["observed_values"] = self._observed[i]

            if self._feat_dyn is not None:
                entry["feat_dynamic_real"] = self._feat_dyn[i]

            if self._feat_sr is not None:
                entry["feat_static_real"] = self._feat_sr[i]

            if self._feat_sc is not None:
                entry["feat_static_cat"] = self._feat_sc[i]

            yield entry

    @staticmethod
    def patch_estimator_transforms(estimator) -> None:
        ShmGluonTSDataset.patch_estimator_transforms(estimator)


# ===========================================================================
# 5. CSV loaders — regular and SHM share the same CSV preprocessing
# ===========================================================================
def load_csv_raw_target(data_path: str, **kwargs) -> Tuple[np.ndarray, str, str]:
    date_column = kwargs.get("date_column", "date")
    freq = kwargs.get("freq", "1h")
    start = kwargs.get("start", None)
    apply_resample = kwargs.get("apply_resample", True)

    logger.info("Loading CSV from %s", data_path)
    df = pd.read_csv(data_path, parse_dates=[date_column])
    df.set_index(date_column, inplace=True)

    dup_count = df.index.duplicated().sum()
    if dup_count > 0:
        logger.info("Removing %d duplicate timestamps", dup_count)
        df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index()

    if apply_resample:
        df = df.resample(freq).mean()

    if start is None:
        start = str(df.index[0])

    raw_target = df.values.T.astype(np.float64)
    logger.info(
        "CSV loaded — %d series × %d timesteps, freq=%s",
        raw_target.shape[0], raw_target.shape[1], freq,
    )
    return raw_target, freq, start


def load_csv_to_regular(data_path: str, **kwargs) -> RegularGluonTSDataset:
    normalize = kwargs.get("normalize", True)
    fill_nan = kwargs.get("fill_nan", True)
    raw_target, freq, start = load_csv_raw_target(data_path, **kwargs)
    arrays = preprocess_arrays(
        raw_target=raw_target,
        freq=freq,
        start=start,
        normalize=normalize,
        fill_nan=fill_nan,
    )
    return RegularGluonTSDataset(arrays)


def load_csv_to_shm(data_path: str, **kwargs) -> ShmRefs:
    normalize = kwargs.get("normalize", True)
    fill_nan = kwargs.get("fill_nan", True)
    raw_target, freq, start = load_csv_raw_target(data_path, **kwargs)
    return preprocess_to_shm(
        raw_target=raw_target,
        freq=freq,
        start=start,
        normalize=normalize,
        fill_nan=fill_nan,
    )


# ===========================================================================
# 6. Demo / smoke test
# ===========================================================================
def demo():
    """
    End-to-end demo: generate random data, preprocess into SHM, build the
    dataset, and iterate — printing shapes and zero-copy confirmation.
    """
    ray.init(ignore_reinit_error=True)

    # ---- generate random data ----
    n_series = 500       # number of time series
    n_timesteps = 720    # e.g. 30 days × 24 hours
    n_features = 5       # dynamic covariates
    n_static = 3         # static real features
    freq = "1h"

    np.random.seed(42)
    raw_target = np.random.randn(n_series, n_timesteps).astype(np.float64)
    # sprinkle some NaNs
    nan_mask = np.random.rand(n_series, n_timesteps) < 0.02
    raw_target[nan_mask] = np.nan

    feat_dynamic = np.random.randn(n_series, n_features, n_timesteps).astype(
        np.float64
    )
    feat_static = np.random.randn(n_series, n_static).astype(np.float64)

    # ---- preprocess → SHM ----
    refs = preprocess_to_shm(
        raw_target=raw_target,
        freq=freq,
        start="2023-01-01",
        feat_dynamic_real=feat_dynamic,
        feat_static_real=feat_static,
        normalize=True,
        fill_nan=True,
    )

    # ---- build GluonTS dataset ----
    dataset = ShmGluonTSDataset(refs)

    print(f"Dataset length: {len(dataset)}")
    print(f"Protocol check: has __iter__={hasattr(dataset, '__iter__')}, "
          f"__len__={hasattr(dataset, '__len__')}")

    # # ---- iterate and verify zero-copy ----
    # for i, entry in enumerate(dataset):
    #     if i >= 3:
    #         break

    #     target_arr = entry["target"]
    #     print(
    #         f"\nSeries {entry['item_id']}:"
    #         f"\n  start           = {entry['start']}"
    #         f"\n  target.shape    = {target_arr.shape}"
    #         f"\n  target.dtype    = {target_arr.dtype}"
    #         f"\n  target.writeable= {target_arr.flags.writeable}"
    #         f"\n  target.base     = {'shared (mmap view)' if target_arr.base is not None else 'owned copy'}"
    #     )

    #     if "feat_dynamic_real" in entry:
    #         print(f"  feat_dyn.shape  = {entry['feat_dynamic_real'].shape}")
    #     if "feat_static_real" in entry:
    #         print(f"  feat_sr.shape   = {entry['feat_static_real'].shape}")
    #     if "observed_values" in entry:
    #         obs = entry["observed_values"]
    #         pct = obs.mean() * 100
    #         print(f"  observed        = {pct:.1f}% non-missing")

    # ---- show memory savings ----
    # import sys
    # target_resolved = ray.get(refs.target_ref)
    # print(f"\n--- Memory analysis ---")
    # print(f"Target array size: {target_resolved.nbytes / 1024 / 1024:.1f} MB")
    # print(f"Python object overhead: {sys.getsizeof(target_resolved)} bytes")
    # print(f"Writeable: {target_resolved.flags.writeable}  (False = zero-copy mmap)")

    ray.shutdown()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demo()
