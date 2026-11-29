import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Optional

import ray


@dataclass(frozen=True)
class CacheEntry:
    key: str
    shm_refs: Any
    metadata: Dict[str, Any]

    def to_response(
        self,
        cache_hit: bool,
        request_ray_put_time_s: float,
        cache_load_time_s: float,
    ) -> Dict[str, Any]:
        return {
            "key": self.key,
            "shm_refs": self.shm_refs,
            "metadata": self.metadata,
            "cache_hit": cache_hit,
            "request_ray_put_time_s": request_ray_put_time_s,
            "cache_load_time_s": cache_load_time_s,
        }


def _max_entries_from_env() -> Optional[int]:
    """Cache capacity in entries, or None for unbounded (the default).

    Unbounded is what this actor has always done: entries live until clear().
    That makes the number of dataset loads equal to the number of distinct cache
    keys no matter what order trials are dispatched in -- which means a
    locality-aware scheduler cannot reduce load work, and an ordering experiment
    against an unbounded cache can only ever measure noise.

    A real cache has finite capacity. Setting DATA_CACHE_MAX_ENTRIES bounds this
    one, at which point dispatch order decides the reload count: grouped
    dispatch touches each key once, interleaved dispatch evicts and re-parses.
    """
    raw = os.environ.get("DATA_CACHE_MAX_ENTRIES", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        print(f"[DataCache] Ignoring non-integer DATA_CACHE_MAX_ENTRIES={raw!r}")
        return None
    if value <= 0:
        print(f"[DataCache] Ignoring non-positive DATA_CACHE_MAX_ENTRIES={value}")
        return None
    return value


@ray.remote
class DataCacheActor:
    def __init__(self, max_entries: Optional[int] = None):
        # OrderedDict gives LRU ordering for free; it behaves exactly like the
        # previous plain dict when max_entries is None.
        self._entries: "OrderedDict[str, CacheEntry]" = OrderedDict()
        # dataset_key -> {name: value}: arrays derived from a cached dataset
        # (see get_or_attach). They share the dataset's slot, so they never
        # count against capacity and are evicted together with it.
        self._extras: Dict[str, Dict[str, Any]] = {}
        self._max_entries = (
            max_entries if max_entries is not None else _max_entries_from_env()
        )
        self._evictions = 0
        if self._max_entries is None:
            print("[DataCache] Capacity: unbounded")
        else:
            print(f"[DataCache] Capacity: {self._max_entries} entr"
                  f"{'y' if self._max_entries == 1 else 'ies'} (LRU)")

    def _touch(self, dataset_key: str) -> None:
        """Mark a key as most recently used. No-op when unbounded."""
        if self._max_entries is not None:
            self._entries.move_to_end(dataset_key)

    def _evict_to_capacity(self) -> None:
        """Drop least-recently-used entries until the cache fits.

        Deleting the CacheEntry releases the ObjectRefs it held, which is what
        lets Ray reclaim the underlying buffers. The next request for an evicted
        key is a genuine miss and re-runs loader_fn -- a full CSV re-parse, not
        a cheap restore from a spill file.
        """
        if self._max_entries is None:
            return
        while len(self._entries) > self._max_entries:
            key, _ = self._entries.popitem(last=False)
            self._extras.pop(key, None)
            self._evictions += 1
            print(f"[DataCache] Evicted LRU key={key} "
                  f"(capacity={self._max_entries}, evictions={self._evictions})")

    def stats(self) -> Dict[str, Any]:
        return {
            "max_entries": self._max_entries,
            "n_entries": len(self._entries),
            "evictions": self._evictions,
            "keys": list(self._entries.keys()),
        }

    def get_entry(self, dataset_key: str) -> Optional[Dict[str, Any]]:
        entry = self._entries.get(dataset_key)
        if entry is None:
            return None
        self._touch(dataset_key)
        return entry.to_response(
            cache_hit=True,
            request_ray_put_time_s=0.0,
            cache_load_time_s=0.0,
        )

    def has_entry(self, dataset_key: str) -> bool:
        return dataset_key in self._entries

    def get_or_load_shm(
        self,
        dataset_key: str,
        data_path: str,
        loader_fn,
        loader_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        entry = self._entries.get(dataset_key)
        if entry is not None:
            self._touch(dataset_key)
            print(f"[DataCache] SHM cache hit for key={dataset_key}")
            return entry.to_response(
                cache_hit=True,
                request_ray_put_time_s=0.0,
                cache_load_time_s=0.0,
            )

        print(f"[DataCache] SHM cache miss for key={dataset_key}. Loading...")
        load_start = time.perf_counter()
        shm_refs = loader_fn(data_path, **loader_kwargs)
        cache_load_time_s = time.perf_counter() - load_start
        ray_put_time_s = float(getattr(shm_refs, "ray_put_time_s", 0.0))
        entry = CacheEntry(
            key=dataset_key,
            shm_refs=shm_refs,
            metadata={
                "data_path": data_path,
                **loader_kwargs,
                "ray_put_time_s": ray_put_time_s,
                "cache_load_time_s": cache_load_time_s,
            },
        )
        self._entries[dataset_key] = entry
        self._evict_to_capacity()
        print(
            f"[DataCache] Stored SHM key={dataset_key} "
            f"n_series={shm_refs.n_series} n_timesteps={shm_refs.n_timesteps} "
            f"ray_put_time_s={ray_put_time_s:.6f}"
        )
        return entry.to_response(
            cache_hit=False,
            request_ray_put_time_s=ray_put_time_s,
            cache_load_time_s=cache_load_time_s,
        )

    def get_or_attach(
        self,
        dataset_key: str,
        name: str,
        builder_fn,
        builder_kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build once and cache a value derived from an already-cached dataset.

        `builder_fn(**builder_kwargs)` runs only on the first request for
        (dataset_key, name); later requests get the same value back. Typical
        use is an ObjectRef to an array every trial would otherwise rebuild
        privately (e.g. TiDE's time features). Stored in the dataset's own
        slot rather than under a new key, so a bounded cache's eviction
        behavior is unchanged.
        """
        if dataset_key not in self._entries:
            raise KeyError(f"no cached dataset for key={dataset_key}; load it first")
        self._touch(dataset_key)
        extras = self._extras.setdefault(dataset_key, {})
        if name in extras:
            return {"value": extras[name], "cache_hit": True, "build_time_s": 0.0}
        start = time.perf_counter()
        extras[name] = builder_fn(**builder_kwargs)
        build_time_s = time.perf_counter() - start
        print(f"[DataCache] Attached {name} to key={dataset_key} ({build_time_s:.3f}s)")
        return {"value": extras[name], "cache_hit": False, "build_time_s": build_time_s}

    def clear_entry(self, dataset_key: str) -> bool:
        if dataset_key not in self._entries:
            return False
        del self._entries[dataset_key]
        self._extras.pop(dataset_key, None)
        print(f"[DataCache] Cleared key={dataset_key}")
        return True

    def clear(self) -> None:
        self._entries.clear()
        self._extras.clear()
        print("[DataCache] Cleared all cached entries")

    def keys(self):
        return sorted(self._entries.keys())

    def get_metadata(self) -> Dict[str, Dict[str, Any]]:
        return {
            key: value.metadata
            for key, value in self._entries.items()
        }
