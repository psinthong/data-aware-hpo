from typing import Any, Dict

import ray
import time


@ray.remote
class DataCacheActor:
    def __init__(self):
        self._entries: Dict[str, Dict[str, Any]] = {}

    def get_entry(self, dataset_key: str) -> Dict[str, Any]:
        return self._entries.get(dataset_key)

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
            return {
                **entry,
                "cache_hit": True,
                "request_ray_put_time_s": 0.0,
                "cache_load_time_s": 0.0,
            }

        print(f"[DataCache] SHM cache miss for key={dataset_key}. Loading...")
        load_start = time.perf_counter()
        shm_refs = loader_fn(data_path, **loader_kwargs)
        cache_load_time_s = time.perf_counter() - load_start
        ray_put_time_s = float(getattr(shm_refs, "ray_put_time_s", 0.0))
        entry = {
            "key": dataset_key,
            "shm_refs": shm_refs,
            "metadata": {
                "data_path": data_path,
                **loader_kwargs,
                "ray_put_time_s": ray_put_time_s,
                "cache_load_time_s": cache_load_time_s,
            },
        }
        self._entries[dataset_key] = entry
        print(
            f"[DataCache] Stored SHM key={dataset_key} "
            f"n_series={shm_refs.n_series} n_timesteps={shm_refs.n_timesteps} "
            f"ray_put_time_s={ray_put_time_s:.6f}"
        )
        return {
            **entry,
            "cache_hit": False,
            "request_ray_put_time_s": ray_put_time_s,
            "cache_load_time_s": cache_load_time_s,
        }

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
            key: value["metadata"]
            for key, value in self._entries.items()
        }
