from pathlib import Path
import hashlib
import json
from typing import Any, Dict, Optional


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
    path = Path(data_path).resolve()
    payload: Dict[str, Any] = {
        "data_path": str(path),
        "file_mtime_ns": path.stat().st_mtime_ns,
        "date_column": date_column,
        "freq": freq,
        "robust_scale": robust_scale,
        "clip_value": clip_value,
        "use_covariates": use_covariates,
        "apply_resample": apply_resample,
    }
    if extra:
        payload["extra"] = extra
    return payload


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
    text = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha1(text.encode()).hexdigest()[:12]
    freq_token = freq or "none"
    return f"dataset_freq_{freq_token}_{digest}"


def make_shm_dataset_key(
    data_path: str,
    freq: str = "1h",
    start: str = "2020-01-01",
    normalize: bool = True,
    fill_nan: bool = True,
    apply_resample: bool = False,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    path = Path(data_path).resolve()
    payload: Dict[str, Any] = {
        "data_path": str(path),
        "file_mtime_ns": path.stat().st_mtime_ns,
        "freq": freq,
        "start": start,
        "normalize": normalize,
        "fill_nan": fill_nan,
        "apply_resample": apply_resample,
    }
    if extra:
        payload["extra"] = extra
    text = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha1(text.encode()).hexdigest()[:12]
    freq_token = freq or "none"
    return f"shm_freq_{freq_token}_{digest}"


if __name__ == "__main__":
    default_path = Path(__file__).resolve().parent / "dataset" / "weather" / "weather.csv"
    key = make_dataset_key(
        data_path=str(default_path),
        freq="min",
        robust_scale=True,
        clip_value=10.0,
        apply_resample=True,
    )
    print(key)
