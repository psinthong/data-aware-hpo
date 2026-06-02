import time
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


@ray.remote
class DataCacheActor:
    def __init__(self):
        self._entries: Dict[str, CacheEntry] = {}

    def get_entry(self, dataset_key: str) -> Optional[Dict[str, Any]]:
        entry = self._entries.get(dataset_key)
        if entry is None:
            return None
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

    def clear_entry(self, dataset_key: str) -> bool:
        if dataset_key not in self._entries:
            return False
        del self._entries[dataset_key]
        print(f"[DataCache] Cleared key={dataset_key}")
        return True

    def clear(self) -> None:
        self._entries.clear()
        print("[DataCache] Cleared all cached entries")

    def keys(self):
        return sorted(self._entries.keys())

    def get_metadata(self) -> Dict[str, Dict[str, Any]]:
        return {
            key: value.metadata
            for key, value in self._entries.items()
        }
