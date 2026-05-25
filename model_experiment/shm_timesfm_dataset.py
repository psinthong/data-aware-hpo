"""
Ray Shared-Memory TimesFM Dataset
=================================
A PyTorch Dataset that yields (context, target) tensor pairs for TimesFM
fine-tuning, sampled as random sliding windows over a Ray-Plasma-backed
(n_series, T) array.

Mirrors the TimeSeriesRandomWindowDataset class in Google's official
fine-tuning example at
    timesfm-forecasting/examples/finetuning/finetune_lora.py
but reads from shared memory so concurrent Ray Tune trials can share one
preprocessed copy of the dataset.

Reuses preprocess_arrays / preprocess_to_shm / ShmRefs / PreprocessedArrays
from shm_gluonts_dataset.py so regular and SHM modes share the exact same
preprocessing path.

Zero-copy invariant
-------------------
* preprocess_to_shm() writes the (n_series, T) float32 target into Plasma
  once via ray.put().
* ShmTimesFMDataset.__init__ calls ray.get() once; the returned array is a
  read-only mmap view of the Plasma page set. An assertion fires immediately
  if that property regresses.
* __getitem__ slices contiguous rows -> contiguous views; torch.from_numpy
  wraps them without copying. The unavoidable copy is per-batch (collate +
  host->device transfer), not per-dataset.
* Use num_workers=0 in the DataLoader so the in-process mmap is preserved.
"""

from __future__ import annotations

import logging
import time
from typing import Tuple

import numpy as np
import ray
import torch
from torch.utils.data import Dataset

from shm_gluonts_dataset import (
    PreprocessedArrays,
    ShmRefs,
    load_csv_raw_target,
    preprocess_arrays,
    preprocess_to_shm,
)

logger = logging.getLogger(__name__)


# ===========================================================================
# 1. SHM-backed TimesFM dataset
# ===========================================================================
class ShmTimesFMDataset(Dataset):
    """Yields (context, target) torch.float32 tensor pairs from sliding
    windows over a Ray-Plasma-backed (n_series, T) array.

    Pre-samples num_samples random (series_idx, t0) pairs at __init__ time
    so iteration is deterministic given a seed, exactly like the official
    TimeSeriesRandomWindowDataset.
    """

    def __init__(
        self,
        refs: ShmRefs,
        context_len: int,
        horizon_len: int,
        num_samples: int = 5000,
        seed: int = 42,
    ) -> None:
        if context_len <= 0 or horizon_len <= 0:
            raise ValueError(
                f"context_len and horizon_len must be positive, got "
                f"context_len={context_len}, horizon_len={horizon_len}"
            )
        if refs.n_timesteps < context_len + horizon_len:
            raise ValueError(
                f"n_timesteps={refs.n_timesteps} is shorter than "
                f"context_len + horizon_len = {context_len + horizon_len}"
            )

        self._refs = refs
        self.context_len = int(context_len)
        self.horizon_len = int(horizon_len)
        self.num_samples = int(num_samples)
        self.seed = int(seed)

        get_start = time.perf_counter()
        self._target: np.ndarray = ray.get(refs.target_ref)
        self.ray_get_time_s = time.perf_counter() - get_start

        assert not self._target.flags.writeable, (
            "target array is writable — ray.get() did not return a zero-copy "
            "mmap view. Ensure preprocess_to_shm placed a NumPy float32 array."
        )

        window_len = self.context_len + self.horizon_len
        valid_series = [
            i for i in range(refs.n_series) if self._target[i].shape[0] >= window_len
        ]
        if not valid_series:
            raise ValueError(
                "No series long enough for the requested context+horizon"
            )

        rng = np.random.default_rng(self.seed)
        series_idx = rng.choice(valid_series, size=self.num_samples, replace=True)
        t_max_per = np.array(
            [self._target[i].shape[0] - window_len + 1 for i in series_idx],
            dtype=np.int64,
        )
        t0 = (rng.random(self.num_samples) * t_max_per).astype(np.int64)
        self._samples: np.ndarray = np.stack([series_idx, t0], axis=1)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        i, t0 = int(self._samples[idx, 0]), int(self._samples[idx, 1])
        ctx_np = self._target[i, t0 : t0 + self.context_len]
        fut_np = self._target[
            i, t0 + self.context_len : t0 + self.context_len + self.horizon_len
        ]
        return torch.from_numpy(ctx_np), torch.from_numpy(fut_np)


# ===========================================================================
# 2. In-process TimesFM dataset (regular mode, for apples-to-apples baseline)
# ===========================================================================
class RegularTimesFMDataset(Dataset):
    """Same sample shape and window-sampling logic as ShmTimesFMDataset, but
    over PreprocessedArrays kept in the worker process.
    """

    def __init__(
        self,
        arrays: PreprocessedArrays,
        context_len: int,
        horizon_len: int,
        num_samples: int = 5000,
        seed: int = 42,
    ) -> None:
        if context_len <= 0 or horizon_len <= 0:
            raise ValueError(
                f"context_len and horizon_len must be positive, got "
                f"context_len={context_len}, horizon_len={horizon_len}"
            )
        if arrays.n_timesteps < context_len + horizon_len:
            raise ValueError(
                f"n_timesteps={arrays.n_timesteps} is shorter than "
                f"context_len + horizon_len = {context_len + horizon_len}"
            )

        self._arrays = arrays
        self._target = arrays.target
        self.context_len = int(context_len)
        self.horizon_len = int(horizon_len)
        self.num_samples = int(num_samples)
        self.seed = int(seed)

        window_len = self.context_len + self.horizon_len
        valid_series = [
            i
            for i in range(arrays.n_series)
            if self._target[i].shape[0] >= window_len
        ]
        if not valid_series:
            raise ValueError(
                "No series long enough for the requested context+horizon"
            )

        rng = np.random.default_rng(self.seed)
        series_idx = rng.choice(valid_series, size=self.num_samples, replace=True)
        t_max_per = np.array(
            [self._target[i].shape[0] - window_len + 1 for i in series_idx],
            dtype=np.int64,
        )
        t0 = (rng.random(self.num_samples) * t_max_per).astype(np.int64)
        self._samples: np.ndarray = np.stack([series_idx, t0], axis=1)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        i, t0 = int(self._samples[idx, 0]), int(self._samples[idx, 1])
        ctx_np = self._target[i, t0 : t0 + self.context_len]
        fut_np = self._target[
            i, t0 + self.context_len : t0 + self.context_len + self.horizon_len
        ]
        return torch.from_numpy(ctx_np), torch.from_numpy(fut_np)


# ===========================================================================
# 3. CSV loaders — accept the same kwargs DataCacheActor passes through
# ===========================================================================
def load_csv_to_timesfm_shm(data_path: str, **kwargs) -> ShmRefs:
    """CSV → preprocess_to_shm. Compatible with DataCacheActor.get_or_load_shm:
    returns ShmRefs with .ray_put_time_s / .n_series / .n_timesteps.

    TimesFM handles instance normalization internally, so we default
    normalize=False; fill_nan=True is kept so the model never sees NaNs.
    """
    normalize = bool(kwargs.get("normalize", False))
    fill_nan = bool(kwargs.get("fill_nan", True))
    raw_target, freq, start = load_csv_raw_target(data_path, **kwargs)
    return preprocess_to_shm(
        raw_target=raw_target,
        freq=freq,
        start=start,
        normalize=normalize,
        fill_nan=fill_nan,
    )


def load_csv_to_timesfm_regular(
    data_path: str,
    *,
    context_len: int,
    horizon_len: int,
    num_samples: int = 5000,
    seed: int = 42,
    **kwargs,
) -> RegularTimesFMDataset:
    normalize = bool(kwargs.get("normalize", False))
    fill_nan = bool(kwargs.get("fill_nan", True))
    raw_target, freq, start = load_csv_raw_target(data_path, **kwargs)
    arrays = preprocess_arrays(
        raw_target=raw_target,
        freq=freq,
        start=start,
        normalize=normalize,
        fill_nan=fill_nan,
    )
    return RegularTimesFMDataset(
        arrays,
        context_len=context_len,
        horizon_len=horizon_len,
        num_samples=num_samples,
        seed=seed,
    )
