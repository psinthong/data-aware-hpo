from pathlib import Path
import hashlib
import json
from typing import Any, Dict, Optional


def _file_identity(data_path: str) -> Dict[str, Any]:
    path = Path(data_path).resolve()
    return {
        "data_path": str(path),
        "file_mtime_ns": path.stat().st_mtime_ns,
    }


def _make_cache_key(prefix: str, freq: Optional[str], payload: Dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha1(text.encode()).hexdigest()[:12]
    freq_token = freq or "none"
    return f"{prefix}_freq_{freq_token}_{digest}"


def _add_extra(payload: Dict[str, Any], extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if extra:
        payload["extra"] = extra
    return payload


def _build_dataset_payload(
    data_path: str,
    date_column: str = "date",
    freq: Optional[str] = None,
    robust_scale: bool = True,
    clip_value: float = 10.0,
    use_covariates: bool = True,
    apply_resample: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        **_file_identity(data_path),
        "date_column": date_column,
        "freq": freq,
        "robust_scale": robust_scale,
        "clip_value": clip_value,
        "use_covariates": use_covariates,
        "apply_resample": apply_resample,
    }
    return _add_extra(payload, extra)


def make_dataset_key(
    data_path: str,
    date_column: str = "date",
    freq: Optional[str] = None,
    robust_scale: bool = True,
    clip_value: float = 10.0,
    use_covariates: bool = True,
    apply_resample: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    payload = _build_dataset_payload(
        data_path=data_path,
        date_column=date_column,
        freq=freq,
        robust_scale=robust_scale,
        clip_value=clip_value,
        use_covariates=use_covariates,
        apply_resample=apply_resample,
        extra=extra,
    )
    return _make_cache_key("dataset", freq, payload)


def make_shm_dataset_key(
    data_path: str,
    freq: str = "1h",
    start: str = "2020-01-01",
    normalize: bool = True,
    fill_nan: bool = True,
    apply_resample: bool = False,
    date_column: str = "date",
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    payload: Dict[str, Any] = {
        **_file_identity(data_path),
        "date_column": date_column,
        "freq": freq,
        "start": start,
        "normalize": normalize,
        "fill_nan": fill_nan,
        "apply_resample": apply_resample,
    }
    return _make_cache_key("shm", freq, _add_extra(payload, extra))


if __name__ == "__main__":
    default_path = (
        Path(__file__).resolve().parent.parent / "dataset" / "weather" / "weather.csv"
    )
    key = make_dataset_key(
        data_path=str(default_path),
        freq="min",
        robust_scale=True,
        clip_value=10.0,
        apply_resample=True,
    )
    print(key)
