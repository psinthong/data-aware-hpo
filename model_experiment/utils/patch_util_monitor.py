import copy
from threading import Lock
from typing import Callable

import numpy as np


_PATCH_LOCK = Lock()
_PATCH_REFCOUNT = 0
_ORIGINAL_GET_DATA = None


def _is_gpu_metric(key: str) -> bool:
    return key.startswith("gpu_util_percent") or key.startswith("vram_util_percent")


def _get_data_with_peak(self):
    if self.stopped:
        return {}

    with self.lock:
        ret_values = copy.deepcopy(self.values)
        for key, val in self.values.items():
            del val[:]

    result = {}
    for k, v in ret_values.items():
        if len(v) == 0:
            continue

        values = np.asarray(v, dtype=float)
        if _is_gpu_metric(k):
            # Ray stores GPUtil GPU and VRAM utilization as fractions.
            values = values * 100.0

        result[k] = float(np.mean(values))
        result[f"peak_{k}"] = float(np.max(values))

        if _is_gpu_metric(k):
            non_zero_values = values[values != 0.0]
            if non_zero_values.size > 0:
                result[f"active_avg_{k}"] = float(np.mean(non_zero_values))
            else:
                result[f"active_avg_{k}"] = 0.0
    return {"perf": result}


def patch_util_monitor() -> Callable[[], None]:
    global _ORIGINAL_GET_DATA
    global _PATCH_REFCOUNT

    from ray.tune.utils.util import UtilMonitor

    with _PATCH_LOCK:
        if _ORIGINAL_GET_DATA is None:
            _ORIGINAL_GET_DATA = UtilMonitor.get_data

        if _PATCH_REFCOUNT == 0:
            UtilMonitor.get_data = _get_data_with_peak
        _PATCH_REFCOUNT += 1

    def restore_monitor() -> None:
        global _PATCH_REFCOUNT

        with _PATCH_LOCK:
            if _PATCH_REFCOUNT == 0:
                return

            _PATCH_REFCOUNT -= 1
            if _PATCH_REFCOUNT == 0 and _ORIGINAL_GET_DATA is not None:
                UtilMonitor.get_data = _ORIGINAL_GET_DATA

    return restore_monitor
