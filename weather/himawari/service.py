"""Self-contained Himawari-9 AI weather forecasting service for Tenkou.

Loads pre-trained models (``lightgbm`` 10/30/60 min direct horizons by default,
plus ``gradient_boosting`` and ``ann`` 10 min) without requiring ``himawari_AI``
on ``sys.path``. Reads real Himawari-9 NetCDF4/HDF5 frames via ``h5py`` (with
``xarray`` fallback) or falls back to a synthetic Bandung ``tbb_13`` sequence,
and produces a 6-step forecast (+10..+60 min) with cloud & risk classification.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
import types
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import joblib
import numpy as np

logger = logging.getLogger(__name__)

# =====================================================================
# CONSTANTS (aligned with himawari_AI/config.py & classification.py)
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
SCALER_CONFIG_PATH = BASE_DIR / "scaler_config.json"
SCALER_JOBLIB_PATH = MODELS_DIR / "scaler.joblib"
BOUNDARY_PATH = BASE_DIR / "KotaBandung.geojson"
ARCHIVE_PATH = DATA_DIR / "historical_bandung_tbb13.npz"

BANDUNG_BBOX: Dict[str, float] = {
    "south": -7.0,
    "north": -6.8,
    "west": 107.5,
    "east": 107.8,
}

NATIVE_INTERVAL_MINUTES: int = 10
MAX_ROLLOUT_STEPS: int = 6  # +10 .. +60 minutes
MAX_ALLOWED_STEPS: int = 36  # up to +360 minutes (6 hours)

CLOUD_BINS: List[float] = [220.0, 260.0]
CLOUD_LABELS: List[str] = ["Hujan", "Mendung", "Tidak Hujan"]
CLOUD_COLORS: List[str] = ["#08285B", "#6A727D", "#B89300"]

RISK_BINS: List[float] = [240.0, 265.0]
RISK_LABELS: List[str] = ["Bahaya", "Waspada", "Aman"]
RISK_COLORS: List[str] = ["#9B0000", "#B89300", "#217C00"]

SUPPORTED_MODELS: Dict[str, Dict[str, str]] = {
    "lightgbm": {
        "10": "lightgbm_10min.joblib",
        "30": "lightgbm_30min.joblib",
        "60": "lightgbm_60min.joblib",
    },
    "xgboost": {
        "10": "xgboost_10min.joblib",
        "30": "xgboost_30min.joblib",
        "60": "xgboost_60min.joblib",
    },
    "catboost": {
        "10": "catboost_10min.joblib",
        "30": "catboost_30min.joblib",
        "60": "catboost_60min.joblib",
    },
    "gradient_boosting": {
        "10": "gradient_boosting_10min.joblib",
    },
    "ann": {
        "10": "ann_10min.joblib",
    },
}
DEFAULT_MODEL: str = "lightgbm"

EVAL_SUMMARIES: Dict[str, Dict[str, Dict[str, float]]] = {
    "lightgbm": {
        "10": {"mae": 1.43, "rmse": 3.01, "r2": 0.88},
        "30": {"mae": 3.36, "rmse": 5.67, "r2": 0.59},
        "60": {"mae": 5.75, "rmse": 8.50, "r2": 0.07},
    },
    "xgboost": {
        "10": {"mae": 1.42, "rmse": 3.02, "r2": 0.88},
        "30": {"mae": 3.31, "rmse": 5.67, "r2": 0.59},
        "60": {"mae": 5.65, "rmse": 8.45, "r2": 0.09},
    },
    "catboost": {
        "10": {"mae": 1.52, "rmse": 3.04, "r2": 0.88},
        "30": {"mae": 3.46, "rmse": 5.68, "r2": 0.59},
        "60": {"mae": 5.86, "rmse": 8.42, "r2": 0.09},
    },
}

WIB = timezone(timedelta(hours=7))
_ORIGIN_RE = re.compile(r"(\d{8})_(\d{4})")

_MODEL_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_LOADED_MODELS: Dict[Tuple[str, str], Any] = {}
_FORECAST_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
_ARCHIVE_CACHE: Optional[Dict[str, Any]] = None
_OPEN_METEO_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_OPEN_METEO_TTL_SECONDS: int = 900  # 15 minutes


# =====================================================================
# UNPICKLING SHIM FOR himawari_AI MODELS
# =====================================================================

class _BaseModelShim:
    """Minimal shim matching ``himawari_AI.models.base.BaseModel``."""

    requires_flat_input: bool = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)  # type: ignore[attr-defined]


class _ANNModelShim(_BaseModelShim):
    """Minimal shim matching ``himawari_AI.models.ann.ANNModel``."""


class _GradientBoostingModelShim(_BaseModelShim):
    """Minimal shim matching ``himawari_AI.models.gradient_boosting.GradientBoostingModel``."""


class _LightGBMModelShim(_BaseModelShim):
    """Minimal shim matching ``himawari_AI.models.lightgbm_model.LightGBMModel``."""


class _XGBoostModelShim(_BaseModelShim):
    """Minimal shim matching ``himawari_AI.models.xgboost_model.XGBoostModel``."""


class _CatBoostModelShim(_BaseModelShim):
    """Minimal shim matching ``himawari_AI.models.catboost_model.CatBoostModel``."""


def _load_joblib_with_shim(model_path: Path) -> Any:
    """Load a ``himawari_AI`` joblib artifact without ``himawari_AI`` on ``sys.path``."""
    shim_models = types.ModuleType("models")
    shim_models.__path__ = []  # mark as package so submodule imports work
    shim_base = types.ModuleType("models.base")
    shim_ann = types.ModuleType("models.ann")
    shim_gb = types.ModuleType("models.gradient_boosting")
    shim_lgb = types.ModuleType("models.lightgbm_model")
    shim_xgb = types.ModuleType("models.xgboost_model")
    shim_cat = types.ModuleType("models.catboost_model")

    shim_base.BaseModel = _BaseModelShim  # type: ignore[attr-defined]
    shim_ann.ANNModel = _ANNModelShim  # type: ignore[attr-defined]
    shim_gb.GradientBoostingModel = _GradientBoostingModelShim  # type: ignore[attr-defined]
    shim_lgb.LightGBMModel = _LightGBMModelShim  # type: ignore[attr-defined]
    shim_xgb.XGBoostModel = _XGBoostModelShim  # type: ignore[attr-defined]
    shim_cat.CatBoostModel = _CatBoostModelShim  # type: ignore[attr-defined]

    shim_models.base = shim_base  # type: ignore[attr-defined]
    shim_models.ann = shim_ann  # type: ignore[attr-defined]
    shim_models.gradient_boosting = shim_gb  # type: ignore[attr-defined]
    shim_models.lightgbm_model = shim_lgb  # type: ignore[attr-defined]
    shim_models.xgboost_model = shim_xgb  # type: ignore[attr-defined]
    shim_models.catboost_model = shim_cat  # type: ignore[attr-defined]

    shims = {
        "models": shim_models,
        "models.base": shim_base,
        "models.ann": shim_ann,
        "models.gradient_boosting": shim_gb,
        "models.lightgbm_model": shim_lgb,
        "models.xgboost_model": shim_xgb,
        "models.catboost_model": shim_cat,
    }

    with _MODEL_LOCK:
        previous = {name: sys.modules.get(name) for name in shims}
        try:
            sys.modules.update(shims)
            return joblib.load(model_path)
        finally:
            for name, old_mod in previous.items():
                if old_mod is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old_mod


def _get_horizon_models(model_name: str) -> Dict[str, Any]:
    """Return a dict mapping horizon key (``'10'``, ``'30'``, ``'60'``) -> loaded model."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Model tidak dikenal: '{model_name}'. Pilihan: {', '.join(SUPPORTED_MODELS)}."
        )

    loaded: Dict[str, Any] = {}
    for horizon_key, fname in SUPPORTED_MODELS[model_name].items():
        cache_k = (model_name, horizon_key)
        if cache_k not in _LOADED_MODELS:
            model_path = MODELS_DIR / fname
            if not model_path.exists():
                raise FileNotFoundError(f"Model artifact not found: {model_path}")
            _LOADED_MODELS[cache_k] = _load_joblib_with_shim(model_path)
        loaded[horizon_key] = _LOADED_MODELS[cache_k]
    return loaded


def _get_model(model_name: str, horizon_key: str = "10") -> Any:
    """Return a single cached fitted model instance."""
    return _get_horizon_models(model_name)[horizon_key]


def _get_window_size(model: Any) -> int:
    """Read expected lag count from the wrapped scikit-learn / LightGBM / XGBoost / CatBoost estimator."""
    inner = getattr(model, "_model", model)
    n_in = int(getattr(inner, "n_features_in_", 0) or 0)
    if n_in > 0:
        return n_in
    feat_names = getattr(inner, "feature_names_", None)
    if feat_names:
        return len(feat_names)
    return 24


# =====================================================================
# SCALER & BIAS CONFIGURATION
# =====================================================================

def _load_scaler_params() -> Dict[str, Any]:
    """Load StandardScaler mean/std and optional bias corrections."""
    params: Dict[str, Any] = {
        "scaler_type": "standard",
        "mean": 252.883,
        "std": 27.633,
        "bias": 0.0,
        "step_bias": [0.0] * MAX_ROLLOUT_STEPS,
        "calibrated": False,
        "source": "default",
    }

    if SCALER_CONFIG_PATH.exists():
        try:
            cfg = json.loads(SCALER_CONFIG_PATH.read_text(encoding="utf-8"))
            params["scaler_type"] = str(cfg.get("scaler_type", "standard"))
            params["mean"] = float(cfg.get("mean", params["mean"]))
            params["std"] = max(1e-6, float(cfg.get("std", params["std"])))
            params["bias"] = float(cfg.get("bias", 0.0))
            raw_step_bias = cfg.get("step_bias") or [0.0] * MAX_ROLLOUT_STEPS
            params["step_bias"] = [
                float(raw_step_bias[i]) if i < len(raw_step_bias) else 0.0
                for i in range(MAX_ROLLOUT_STEPS)
            ]
            params["calibrated"] = bool(cfg.get("calibrated", False))
            params["source"] = str(cfg.get("source", "scaler_config.json"))
        except Exception as exc:
            logger.warning("Failed to read scaler_config.json: %s", exc)

    if SCALER_JOBLIB_PATH.exists():
        try:
            scaler_obj = joblib.load(SCALER_JOBLIB_PATH)
            mean_arr = getattr(scaler_obj, "mean_", None)
            scale_arr = getattr(scaler_obj, "scale_", None)
            if mean_arr is not None and scale_arr is not None:
                params["mean"] = float(np.asarray(mean_arr).ravel()[0])
                params["std"] = max(1e-6, float(np.asarray(scale_arr).ravel()[0]))
                params["calibrated"] = True
                params["source"] = "scaler.joblib"
        except Exception as exc:
            logger.warning("Failed to load scaler.joblib: %s", exc)

    return params


# =====================================================================
# NETCDF LOADER & SYNTHETIC BANDUNG FALLBACK
# =====================================================================

def _candidate_netcdf_dirs() -> List[Path]:
    """Return candidate directories to scan for Himawari-9 NetCDF files."""
    dirs: List[Path] = []
    env_dir = os.environ.get("HIMAWARI_NETCDF_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.append(DATA_DIR)
    dirs.append(REPO_ROOT / "himawari_AI" / "data_bandung")
    dirs.append(REPO_ROOT / "himawari_AI" / "data" / "data_bandung" / "jma" / "netcdf")
    return dirs


def _discover_netcdf_files() -> Tuple[Optional[Path], List[Path]]:
    """Find the first candidate directory with ``.nc`` files, sorted chronologically."""
    for directory in _candidate_netcdf_dirs():
        if not directory.exists():
            continue
        files = sorted(directory.rglob("*.nc"))
        if files:
            return directory, files
    return None, []


def _extract_origin_key(path: Path) -> Optional[str]:
    """Return ``YYYYMMDD_HHMM`` key from a Himawari NetCDF filename."""
    m = _ORIGIN_RE.search(path.stem)
    return f"{m.group(1)}_{m.group(2)}" if m else None


def _parse_origin_from_filename(path: Path) -> str:
    """Extract ISO-8601 WIB timestamp from ``..._YYYYMMDD_HHMM_...nc``."""
    key = _extract_origin_key(path)
    if key:
        try:
            dt_utc = datetime.strptime(key, "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
            return dt_utc.astimezone(WIB).isoformat(timespec="minutes")
        except ValueError:
            pass
    return datetime.now(WIB).replace(second=0, microsecond=0).isoformat(timespec="minutes")


def _build_available_origins(files: List[Path], min_index: int, max_samples: int = 48) -> List[Dict[str, str]]:
    """Sample hourly replay origins from available NetCDF files, always including the latest."""
    if len(files) <= min_index:
        return []
    eligible = files[min_index:]
    hourly: List[Path] = []
    for f in eligible:
        key = _extract_origin_key(f)
        if key and key.endswith("00"):
            hourly.append(f)
    if not hourly:
        hourly = eligible[::6]
    sampled = hourly[-(max_samples - 1):] if len(hourly) >= max_samples else list(hourly)
    if eligible[-1] not in sampled:
        sampled.append(eligible[-1])

    out: List[Dict[str, str]] = []
    for f in sampled:
        key = _extract_origin_key(f) or f.stem
        iso = _parse_origin_from_filename(f)
        label = f"{iso[:10]} {iso[11:16]} WIB"
        out.append({"key": key, "label": label})
    return out


def _read_single_nc_tbb13(nc_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read ``(lats_desc, lons_asc, tbb_2d_north_to_south)`` from one NetCDF4/HDF5 file.

    Uses ``h5py`` directly for speed and minimal dependencies, falling back to
    ``xarray`` if ``h5py`` is unavailable or fails.
    """
    try:
        import h5py  # type: ignore

        with h5py.File(nc_path, "r") as f:
            lats = np.asarray(f["latitude"][:], dtype=np.float64)
            lons = np.asarray(f["longitude"][:], dtype=np.float64)
            ds_tbb = f["tbb_13"]
            raw = np.asarray(ds_tbb[:], dtype=np.float64)
            if raw.ndim > 2:
                raw = raw[0]

            fill_val = ds_tbb.attrs.get("_FillValue")
            missing_val = ds_tbb.attrs.get("missing_value")
            if fill_val is not None:
                fv = float(np.asarray(fill_val).ravel()[0])
                raw = np.where(raw == fv, np.nan, raw)
            if missing_val is not None:
                mv = float(np.asarray(missing_val).ravel()[0])
                raw = np.where(raw == mv, np.nan, raw)

            scale_factor = ds_tbb.attrs.get("scale_factor")
            add_offset = ds_tbb.attrs.get("add_offset")
            if scale_factor is not None:
                raw = raw * float(np.asarray(scale_factor).ravel()[0])
            if add_offset is not None:
                raw = raw + float(np.asarray(add_offset).ravel()[0])

        lat_mask = (lats >= BANDUNG_BBOX["south"] - 1e-4) & (lats <= BANDUNG_BBOX["north"] + 1e-4)
        lon_mask = (lons >= BANDUNG_BBOX["west"] - 1e-4) & (lons <= BANDUNG_BBOX["east"] + 1e-4)
        lats = lats[lat_mask]
        lons = lons[lon_mask]
        arr = raw[np.ix_(lat_mask, lon_mask)]

        if lats[0] < lats[-1]:
            lats = lats[::-1]
            arr = arr[::-1, :]
        if lons[0] > lons[-1]:
            lons = lons[::-1]
            arr = arr[:, ::-1]

        finite_mask = np.isfinite(arr)
        if not finite_mask.all():
            fill = float(np.nanmean(arr)) if finite_mask.any() else 252.883
            arr = np.where(finite_mask, arr, fill)
        return lats, lons, arr
    except ImportError:
        pass

    import xarray as xr  # type: ignore

    with xr.open_dataset(nc_path) as ds:
        if "tbb_13" not in ds.data_vars:
            raise KeyError(f"Missing 'tbb_13' in {nc_path.name}")
        lat_vals = ds["latitude"].values
        lat_slice = (
            slice(BANDUNG_BBOX["north"], BANDUNG_BBOX["south"])
            if lat_vals[0] > lat_vals[-1]
            else slice(BANDUNG_BBOX["south"], BANDUNG_BBOX["north"])
        )
        sub = ds["tbb_13"].sel(
            latitude=lat_slice,
            longitude=slice(BANDUNG_BBOX["west"], BANDUNG_BBOX["east"]),
        )
        if sub["latitude"].values[0] < sub["latitude"].values[-1]:
            sub = sub.isel(latitude=slice(None, None, -1))
        if sub["longitude"].values[0] > sub["longitude"].values[-1]:
            sub = sub.isel(longitude=slice(None, None, -1))

        arr = np.asarray(sub.values, dtype=np.float64)
        if arr.ndim > 2:
            arr = arr[0]
        finite_mask = np.isfinite(arr)
        if not finite_mask.all():
            fill = float(np.nanmean(arr)) if finite_mask.any() else 252.883
            arr = np.where(finite_mask, arr, fill)
        return (
            np.asarray(sub["latitude"].values, dtype=np.float64),
            np.asarray(sub["longitude"].values, dtype=np.float64),
            arr,
        )


def _load_netcdf_window(
    window_size: int,
    origin: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, Dict[str, float], int, int, float, str, str, int, List[Dict[str, str]]]]:
    """Load ``window_size`` NetCDF frames ending at ``origin`` (or latest file)."""
    _, files = _discover_netcdf_files()
    if len(files) < window_size:
        return None

    end_idx = len(files) - 1
    if origin:
        matched = [i for i, f in enumerate(files) if _extract_origin_key(f) == origin or f.stem == origin]
        if matched:
            end_idx = max(window_size - 1, matched[-1])

    selected = files[end_idx - window_size + 1: end_idx + 1]
    available_origins = _build_available_origins(files, min_index=window_size - 1)

    try:
        frames: List[np.ndarray] = []
        bbox = dict(BANDUNG_BBOX)
        rows = cols = 0
        step_deg = 0.05

        for nc_path in selected:
            lats, lons, arr = _read_single_nc_tbb13(nc_path)
            if rows == 0:
                rows, cols = arr.shape
                bbox = {
                    "south": float(np.min(lats)),
                    "north": float(np.max(lats)),
                    "west": float(np.min(lons)),
                    "east": float(np.max(lons)),
                }
                if len(lats) > 1:
                    step_deg = float(abs(lats[1] - lats[0]))
            frames.append(arr)
    except Exception as exc:
        logger.warning("NetCDF load failed (%s); falling back to synthetic sample.", exc)
        return None

    frames_3d = np.stack(frames, axis=0)
    origin_iso = _parse_origin_from_filename(selected[-1])
    origin_key = _extract_origin_key(selected[-1]) or selected[-1].stem
    cache_token = f"{origin_key}:{len(files)}"
    return frames_3d, bbox, rows, cols, step_deg, origin_iso, cache_token, len(files), available_origins


def _current_10min_origin() -> datetime:
    """Return current WIB time rounded down to the nearest 10-minute mark."""
    now = datetime.now(WIB).replace(second=0, microsecond=0)
    return now.replace(minute=(now.minute // NATIVE_INTERVAL_MINUTES) * NATIVE_INTERVAL_MINUTES)


def _parse_origin_key_wib(key: str) -> Optional[datetime]:
    """Parse ``YYYYMMDD_HHMM`` (UTC) into a timezone-aware WIB ``datetime``."""
    try:
        dt_utc = datetime.strptime(key, "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
        return dt_utc.astimezone(WIB)
    except ValueError:
        return None


def _select_historical_index_for_realtime(
    origin_keys: List[str],
    min_index: int,
    now_wib: datetime,
) -> int:
    """Pick the historical index matching ``now_wib`` weekday/weekend & time-of-day."""
    target_min = now_wib.hour * 60 + now_wib.minute
    target_weekend = now_wib.weekday() >= 5

    best_score: Optional[Tuple[int, int]] = None
    best_indices: List[int] = []

    for idx in range(min_index, len(origin_keys)):
        dt_wib = _parse_origin_key_wib(origin_keys[idx])
        if dt_wib is None:
            continue
        diff = abs((dt_wib.hour * 60 + dt_wib.minute) - target_min)
        circ_diff = min(diff, 1440 - diff)
        weekend_mismatch = 0 if (dt_wib.weekday() >= 5) == target_weekend else 1
        score = (weekend_mismatch, circ_diff)
        if best_score is None or score < best_score:
            best_score = score
            best_indices = [idx]
        elif score == best_score:
            best_indices.append(idx)

    if not best_indices:
        return len(origin_keys) - 1
    return best_indices[now_wib.day % len(best_indices)]


def _load_historical_archive() -> Optional[Dict[str, Any]]:
    """Load and cache ``historical_bandung_tbb13.npz`` if available."""
    global _ARCHIVE_CACHE
    if _ARCHIVE_CACHE is not None:
        return _ARCHIVE_CACHE
    if not ARCHIVE_PATH.exists():
        return None

    with np.load(ARCHIVE_PATH, allow_pickle=False) as z:
        tbb_13 = np.asarray(z["tbb_13"], dtype=np.float64)
        origin_keys = [str(k) for k in z["origin_keys"].tolist()]
        lats = np.asarray(z["lats"], dtype=np.float64)
        lons = np.asarray(z["lons"], dtype=np.float64)

    bbox = {
        "south": float(np.min(lats)),
        "north": float(np.max(lats)),
        "west": float(np.min(lons)),
        "east": float(np.max(lons)),
    }
    step_deg = float(abs(lats[1] - lats[0])) if len(lats) > 1 else 0.05
    _ARCHIVE_CACHE = {
        "tbb_13": tbb_13,
        "origin_keys": origin_keys,
        "rows": int(tbb_13.shape[1]),
        "cols": int(tbb_13.shape[2]),
        "bbox": bbox,
        "step_deg": step_deg,
    }
    return _ARCHIVE_CACHE


def _build_archive_origins(origin_keys: List[str], min_index: int, max_samples: int = 48) -> List[Dict[str, str]]:
    """Sample hourly replay origins from archive keys, always including the latest."""
    if len(origin_keys) <= min_index:
        return []
    eligible = origin_keys[min_index:]
    hourly = [k for k in eligible if k.endswith("00")]
    if not hourly:
        hourly = eligible[::6]
    sampled = hourly[-(max_samples - 1):] if len(hourly) >= max_samples else list(hourly)
    if eligible[-1] not in sampled:
        sampled.append(eligible[-1])

    out: List[Dict[str, str]] = []
    for key in sampled:
        dt_wib = _parse_origin_key_wib(key)
        label = dt_wib.strftime("%Y-%m-%d %H:%M WIB") if dt_wib else key
        out.append({"key": key, "label": label})
    return out


def _load_archive_window(
    window_size: int,
    origin: Optional[str],
    realtime: bool,
) -> Optional[Tuple[np.ndarray, Dict[str, float], int, int, float, str, str, int, List[Dict[str, str]], str]]:
    """Load a ``window_size`` window from ``historical_bandung_tbb13.npz``."""
    arc = _load_historical_archive()
    if arc is None or len(arc["origin_keys"]) < window_size:
        return None

    origin_keys = arc["origin_keys"]
    available_origins = _build_archive_origins(origin_keys, min_index=window_size - 1)
    available_origins = [{"key": "realtime", "label": "Real-Time (Dummy Historis)"}] + available_origins

    if realtime:
        now_wib = _current_10min_origin()
        end_idx = _select_historical_index_for_realtime(origin_keys, window_size - 1, now_wib)
        origin_iso = now_wib.isoformat(timespec="minutes")
        src_dt = _parse_origin_key_wib(origin_keys[end_idx])
        dummy_source_time = src_dt.strftime("%Y-%m-%d %H:%M WIB") if src_dt else origin_keys[end_idx]
        token = f"rt:{origin_iso}:{origin_keys[end_idx]}"
    else:
        end_idx = len(origin_keys) - 1
        if origin:
            matched = [i for i, k in enumerate(origin_keys) if k == origin]
            if matched:
                end_idx = max(window_size - 1, matched[-1])
        src_dt = _parse_origin_key_wib(origin_keys[end_idx])
        origin_iso = src_dt.isoformat(timespec="minutes") if src_dt else _current_10min_origin().isoformat(timespec="minutes")
        dummy_source_time = ""
        token = f"{origin_keys[end_idx]}:{len(origin_keys)}"

    frames_3d = arc["tbb_13"][end_idx - window_size + 1: end_idx + 1].copy()
    return (
        frames_3d,
        dict(arc["bbox"]),
        arc["rows"],
        arc["cols"],
        arc["step_deg"],
        origin_iso,
        token,
        len(origin_keys),
        available_origins,
        dummy_source_time,
    )


def _generate_synthetic_window(
    window_size: int,
) -> Tuple[np.ndarray, Dict[str, float], int, int, float, str, str, int, List[Dict[str, str]]]:
    """Generate a realistic synthetic Bandung ``tbb_13`` window when no NetCDF is available."""
    step_deg = 0.01
    lats = np.round(np.arange(BANDUNG_BBOX["north"], BANDUNG_BBOX["south"] - 1e-9, -step_deg), 4)
    lons = np.round(np.arange(BANDUNG_BBOX["west"], BANDUNG_BBOX["east"] + 1e-9, step_deg), 4)
    rows, cols = len(lats), len(lons)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    origin_dt = _current_10min_origin()
    frames: List[np.ndarray] = []

    for idx in range(window_size):
        steps_back = window_size - 1 - idx
        c1_lat = -6.91 + 0.0022 * (steps_back - 3)
        c1_lon = 107.63 - 0.0028 * (steps_back - 3)
        d1_sq = ((lat_grid - c1_lat) / 0.042) ** 2 + ((lon_grid - c1_lon) / 0.055) ** 2

        c2_lat = -6.86 + 0.0015 * (steps_back - 2)
        c2_lon = 107.56 - 0.0020 * (steps_back - 2)
        d2_sq = ((lat_grid - c2_lat) / 0.050) ** 2 + ((lon_grid - c2_lon) / 0.065) ** 2

        clear_bg = 278.0 + 3.0 * np.sin((lat_grid + 6.9) * 18.0) * np.cos((lon_grid - 107.65) * 14.0)
        deep_convective = 66.0 * np.exp(-0.5 * d1_sq)
        mid_overcast = 34.0 * np.exp(-0.5 * d2_sq)
        tbb = np.clip(clear_bg - deep_convective - mid_overcast, 198.0, 295.0)
        frames.append(tbb)

    frames_3d = np.stack(frames, axis=0)
    origin_iso = origin_dt.isoformat(timespec="minutes")
    return frames_3d, dict(BANDUNG_BBOX), rows, cols, step_deg, origin_iso, origin_iso, 0, []


# =====================================================================
# CLASSIFICATION & MULTI-HORIZON ROLLOUT
# =====================================================================

def _classify_grid(values_flat: np.ndarray, bins: List[float]) -> np.ndarray:
    """Classify flat ``tbb_13`` Kelvin values into discrete class indices."""
    return np.digitize(values_flat, bins=bins, right=False).astype(np.int32)


def _summarize_frame(tbb_flat: np.ndarray, cloud_idx: np.ndarray, risk_idx: np.ndarray) -> Dict[str, Any]:
    """Compute min/mean/max TBB and class percentages for a single frame."""
    total = max(1, int(tbb_flat.size))
    cloud_counts = np.bincount(cloud_idx, minlength=len(CLOUD_LABELS))
    risk_counts = np.bincount(risk_idx, minlength=len(RISK_LABELS))
    return {
        "min_tbb_k": round(float(np.min(tbb_flat)), 2),
        "mean_tbb_k": round(float(np.mean(tbb_flat)), 2),
        "max_tbb_k": round(float(np.max(tbb_flat)), 2),
        "cloud_pct": [round(float(c) * 100.0 / total, 1) for c in cloud_counts[:len(CLOUD_LABELS)]],
        "risk_pct": [round(float(r) * 100.0 / total, 1) for r in risk_counts[:len(RISK_LABELS)]],
    }


def _fetch_open_meteo_bandung_hourly() -> Optional[List[Dict[str, Any]]]:
    """Fetch 4-day hourly Open-Meteo forecast for 5 Bandung points (4 corners + center)."""
    now_ts = time.time()
    if _OPEN_METEO_CACHE["data"] is not None and (now_ts - _OPEN_METEO_CACHE["ts"]) < _OPEN_METEO_TTL_SECONDS:
        return _OPEN_METEO_CACHE["data"]

    pts = [
        (BANDUNG_BBOX["north"], BANDUNG_BBOX["west"]),
        (BANDUNG_BBOX["north"], BANDUNG_BBOX["east"]),
        (BANDUNG_BBOX["south"], BANDUNG_BBOX["west"]),
        (BANDUNG_BBOX["south"], BANDUNG_BBOX["east"]),
        (-6.90, 107.65),
    ]
    lats_q = ",".join(f"{p[0]:.2f}" for p in pts)
    lons_q = ",".join(f"{p[1]:.2f}" for p in pts)
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lats_q}&longitude={lons_q}"
        "&hourly=precipitation,cloud_cover,temperature_2m,weather_code"
        "&forecast_days=4&timezone=Asia%2FJakarta"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Tenkou-TK/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if isinstance(payload, dict):
            payload = [payload]
        if not isinstance(payload, list) or len(payload) < 4:
            return None
        _OPEN_METEO_CACHE["ts"] = now_ts
        _OPEN_METEO_CACHE["data"] = payload
        return payload
    except Exception as exc:
        logger.warning("Open-Meteo 72h fetch failed (%s); using offline fallback.", exc)
        return None


def _open_meteo_point_to_tbb_k(temp_c: float, cloud_pct: float, precip_mm: float, wmo_code: float) -> float:
    """Convert surface temp, cloud cover, and precipitation to equivalent Band-13 TBB (K)."""
    clear_tbb = (temp_c + 273.15) - 10.0
    cloud_drop = (max(0.0, min(100.0, cloud_pct)) / 100.0) * 42.0
    rain_drop = 0.0
    if precip_mm > 0.05:
        rain_drop = min(48.0, 22.0 + 10.0 * float(np.log1p(precip_mm * 3.0)))
    elif wmo_code >= 51:
        rain_drop = 20.0
    return float(np.clip(clear_tbb - cloud_drop - rain_drop, 195.0, 305.0))


def _open_meteo_hour_to_grid(
    om_points: List[Dict[str, Any]],
    target_dt: datetime,
    rows: int,
    cols: int,
    bbox: Dict[str, float],
) -> Optional[np.ndarray]:
    """Interpolate Open-Meteo hourly forecast at ``target_dt`` onto ``(rows, cols)`` Kelvin grid."""
    target_key = target_dt.strftime("%Y-%m-%dT%H:00")
    corner_tbb: List[float] = []
    for pt in om_points[:4]:
        hourly = pt.get("hourly") or {}
        times_list = hourly.get("time") or []
        if target_key in times_list:
            idx = times_list.index(target_key)
        elif times_list:
            # Nearest hour fallback
            idx = min(len(times_list) - 1, max(0, len(times_list) // 2))
        else:
            return None
        temp_c = float((hourly.get("temperature_2m") or [24.0])[idx] or 24.0)
        cloud_pct = float((hourly.get("cloud_cover") or [50.0])[idx] or 50.0)
        precip_mm = float((hourly.get("precipitation") or [0.0])[idx] or 0.0)
        wmo = float((hourly.get("weather_code") or [0])[idx] or 0)
        corner_tbb.append(_open_meteo_point_to_tbb_k(temp_c, cloud_pct, precip_mm, wmo))

    nw, ne, sw, se = corner_tbb[0], corner_tbb[1], corner_tbb[2], corner_tbb[3]
    fy = np.linspace(0.0, 1.0, rows)[:, None]
    fx = np.linspace(0.0, 1.0, cols)[None, :]
    grid = (nw * (1.0 - fx) + ne * fx) * (1.0 - fy) + (sw * (1.0 - fx) + se * fx) * fy
    return np.clip(grid.ravel(), 180.0, 320.0)


def run_forecast(
    model_name: str = DEFAULT_MODEL,
    origin: Optional[str] = None,
    steps: int = MAX_ROLLOUT_STEPS,
    horizon_hours: Optional[int] = None,
    model_horizon: str = "auto",
    source_mode: str = "hybrid",
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Run Himawari-9 ``tbb_13`` forecast with configurable horizon & source mode."""
    model_horizon = (model_horizon or "auto").strip().lower()
    if model_horizon not in ("auto", "10", "30", "60"):
        raise ValueError(f"model_horizon tidak valid: '{model_horizon}'.")
    source_mode = (source_mode or "hybrid").strip().lower()
    if source_mode not in ("hybrid", "model", "open_meteo"):
        raise ValueError(f"source_mode tidak valid: '{source_mode}'.")

    if horizon_hours is not None:
        horizon_hours = max(1, min(72, int(horizon_hours)))
        steps = 36 if horizon_hours >= 6 else max(1, horizon_hours * 6)
    else:
        steps = max(1, min(MAX_ALLOWED_STEPS, int(steps)))
    horizon_models = _get_horizon_models(model_name)
    max_window = max(_get_window_size(m) for m in horizon_models.values())
    scaler = _load_scaler_params()

    is_realtime = origin is None or origin == "" or origin == "realtime"
    dummy_source_time = ""

    if not is_realtime:
        nc_result = _load_netcdf_window(max_window, origin=origin)
        if nc_result is not None:
            frames_3d, bbox, rows, cols, step_deg, origin_iso, token, file_count, available_origins = nc_result
            available_origins = [{"key": "realtime", "label": "Real-Time (Dummy Historis)"}] + available_origins
            data_mode = "netcdf"
        else:
            arc_result = _load_archive_window(max_window, origin=origin, realtime=False)
            if arc_result is not None:
                (
                    frames_3d, bbox, rows, cols, step_deg, origin_iso,
                    token, file_count, available_origins, dummy_source_time,
                ) = arc_result
                data_mode = "historical_archive"
            else:
                frames_3d, bbox, rows, cols, step_deg, origin_iso, token, file_count, available_origins = (
                    _generate_synthetic_window(max_window)
                )
                data_mode = "synthetic_sample"
    else:
        arc_result = _load_archive_window(max_window, origin=None, realtime=True)
        if arc_result is not None:
            (
                frames_3d, bbox, rows, cols, step_deg, origin_iso,
                token, file_count, available_origins, dummy_source_time,
            ) = arc_result
            data_mode = "realtime_dummy"
        else:
            nc_result = _load_netcdf_window(max_window, origin=None)
            if nc_result is not None:
                frames_3d, bbox, rows, cols, step_deg, _, _, file_count, available_origins = nc_result
                now_wib = _current_10min_origin()
                origin_iso = now_wib.isoformat(timespec="minutes")
                dummy_source_time = _parse_origin_from_filename(_discover_netcdf_files()[1][-1])
                token = f"rt:{origin_iso}"
                available_origins = [{"key": "realtime", "label": "Real-Time (Dummy Historis)"}] + available_origins
                data_mode = "realtime_dummy"
            else:
                frames_3d, bbox, rows, cols, step_deg, origin_iso, token, file_count, available_origins = (
                    _generate_synthetic_window(max_window)
                )
                data_mode = "synthetic_sample"

    cache_key = (
        model_name,
        data_mode,
        f"{token}:{steps}:{horizon_hours}:{model_horizon}:{source_mode}:{scaler['mean']}:{scaler['std']}",
    )
    if not force_refresh:
        with _CACHE_LOCK:
            cached = _FORECAST_CACHE.get(cache_key)
            if cached is not None:
                return cached

    n_pixels = rows * cols
    flat_frames = frames_3d.reshape(max_window, n_pixels)
    obs_scaled = ((flat_frames - scaler["mean"]) / scaler["std"]).T.copy()  # (n_pixels, max_window)

    origin_dt = datetime.fromisoformat(origin_iso)
    horizons_min: List[int] = [0]
    times: List[str] = [origin_dt.isoformat(timespec="minutes")]
    frame_sources: List[str] = ["observed"]
    tbb_frames: List[List[float]] = []
    cloud_frames: List[List[int]] = []
    risk_frames: List[List[int]] = []
    summaries: List[Dict[str, Any]] = []

    # Frame 0: observed / t0
    t0_flat = flat_frames[-1]
    t0_cloud = _classify_grid(t0_flat, CLOUD_BINS)
    t0_risk = _classify_grid(t0_flat, RISK_BINS)
    tbb_frames.append([round(float(v), 2) for v in t0_flat])
    cloud_frames.append(t0_cloud.tolist())
    risk_frames.append(t0_risk.tolist())
    summaries.append(_summarize_frame(t0_flat, t0_cloud, t0_risk))

    # 10-min / 30-min / 60-min ML forecast depending on model_horizon & source_mode
    direct_horizons = sorted(int(k) for k in horizon_models.keys())
    effective_model_horizon = model_horizon if (model_horizon == "auto" or model_horizon in horizon_models) else "10"

    if source_mode != "open_meteo":
        bias = float(scaler["bias"])
        step_bias = scaler["step_bias"]

        if effective_model_horizon in ("30", "60") and effective_model_horizon in horizon_models:
            step_min = int(effective_model_horizon)
            sel_model = horizon_models[effective_model_horizon]
            w_sel = _get_window_size(sel_model)
            n_sel_steps = max(1, (steps * NATIVE_INTERVAL_MINUTES) // step_min)
            sel_window = obs_scaled[:, -w_sel:].copy()
            stride_steps = max(1, step_min // NATIVE_INTERVAL_MINUTES)
            for s_i in range(n_sel_steps):
                lead_min = (s_i + 1) * step_min
                pred_scaled = np.asarray(sel_model.predict(sel_window), dtype=np.float64).ravel() + bias
                shift = min(stride_steps, w_sel)
                if shift < w_sel:
                    sel_window[:, :-shift] = sel_window[:, shift:]
                sel_window[:, -shift:] = pred_scaled[:, None]
                pred_k = np.clip(pred_scaled * scaler["std"] + scaler["mean"], 180.0, 320.0)
                c_idx = _classify_grid(pred_k, CLOUD_BINS)
                r_idx = _classify_grid(pred_k, RISK_BINS)
                horizons_min.append(lead_min)
                times.append((origin_dt + timedelta(minutes=lead_min)).isoformat(timespec="minutes"))
                frame_sources.append("himawari_ai")
                tbb_frames.append([round(float(v), 2) for v in pred_k])
                cloud_frames.append(c_idx.tolist())
                risk_frames.append(r_idx.tolist())
                summaries.append(_summarize_frame(pred_k, c_idx, r_idx))
        else:
            model_10 = horizon_models["10"]
            w10 = _get_window_size(model_10)
            rollout_window = obs_scaled[:, -w10:].copy()
            for step_idx in range(steps):
                lead_min = (step_idx + 1) * NATIVE_INTERVAL_MINUTES
                lead_key = str(lead_min)
                step_bias_val = float(step_bias[step_idx]) if step_idx < len(step_bias) else 0.0

                pred_10_scaled = np.asarray(model_10.predict(rollout_window), dtype=np.float64).ravel()
                pred_10_scaled = pred_10_scaled + bias + step_bias_val
                rollout_window[:, :-1] = rollout_window[:, 1:]
                rollout_window[:, -1] = pred_10_scaled

                if effective_model_horizon == "auto" and lead_key in horizon_models and lead_key != "10":
                    direct_model = horizon_models[lead_key]
                    w_dir = _get_window_size(direct_model)
                    pred_scaled = np.asarray(
                        direct_model.predict(obs_scaled[:, -w_dir:]), dtype=np.float64
                    ).ravel()
                else:
                    pred_scaled = pred_10_scaled

                pred_k = np.clip(pred_scaled * scaler["std"] + scaler["mean"], 180.0, 320.0)
                c_idx = _classify_grid(pred_k, CLOUD_BINS)
                r_idx = _classify_grid(pred_k, RISK_BINS)

                horizons_min.append(lead_min)
                times.append((origin_dt + timedelta(minutes=lead_min)).isoformat(timespec="minutes"))
                frame_sources.append("himawari_ai")
                tbb_frames.append([round(float(v), 2) for v in pred_k])
                cloud_frames.append(c_idx.tolist())
                risk_frames.append(r_idx.tolist())
                summaries.append(_summarize_frame(pred_k, c_idx, r_idx))

    # Open-Meteo extension: 6..72h in hybrid mode, or 1..72h in open_meteo-only mode
    ext_start_hr = 1 if source_mode == "open_meteo" else 7
    ext_end_hr = (horizon_hours or 72) if source_mode == "open_meteo" else (horizon_hours or 0)
    if source_mode != "model" and ext_end_hr >= ext_start_hr:
        om_points = _fetch_open_meteo_bandung_hourly()
        last_himawari_flat = np.asarray(tbb_frames[-1], dtype=np.float64)
        for hr in range(ext_start_hr, ext_end_hr + 1):
            lead_min = hr * 60
            target_dt = origin_dt + timedelta(minutes=lead_min)
            om_grid = _open_meteo_hour_to_grid(om_points, target_dt, rows, cols, bbox) if om_points else None
            if om_grid is not None:
                ext_flat = om_grid
                src_tag = "open_meteo"
            else:
                diurnal = 12.0 * np.cos((target_dt.hour - 14) * np.pi / 12.0)
                ext_flat = np.clip(scaler["mean"] + diurnal + (last_himawari_flat - np.mean(last_himawari_flat)) * 0.35, 195.0, 300.0)
                src_tag = "open_meteo_fallback"
            c_idx = _classify_grid(ext_flat, CLOUD_BINS)
            r_idx = _classify_grid(ext_flat, RISK_BINS)
            horizons_min.append(lead_min)
            times.append(target_dt.isoformat(timespec="minutes"))
            frame_sources.append(src_tag)
            tbb_frames.append([round(float(v), 2) for v in ext_flat])
            cloud_frames.append(c_idx.tolist())
            risk_frames.append(r_idx.tolist())
            summaries.append(_summarize_frame(ext_flat, c_idx, r_idx))

    all_vals = np.asarray(tbb_frames, dtype=np.float64)
    if data_mode == "realtime_dummy":
        selected_origin_key = "realtime"
    elif data_mode in ("netcdf", "historical_archive"):
        selected_origin_key = token.split(":")[0]
    else:
        selected_origin_key = ""
    payload: Dict[str, Any] = {
        "status": "success",
        "model": model_name,
        "window_size": max_window,
        "direct_horizons": direct_horizons,
        "available_model_horizons": [str(h) for h in direct_horizons],
        "model_horizon": effective_model_horizon,
        "source_mode": source_mode,
        "eval_summary": EVAL_SUMMARIES.get(model_name),
        "data_mode": data_mode,
        "dummy_source_time": dummy_source_time,
        "netcdf_files_found": file_count,
        "selected_origin": selected_origin_key,
        "available_origins": available_origins,
        "scaler_calibrated": scaler["calibrated"],
        "scaler_source": scaler["source"],
        "origin_time": origin_iso,
        "bbox": bbox,
        "rows": rows,
        "cols": cols,
        "step_deg": round(step_deg, 5),
        "horizons_min": horizons_min,
        "times": times,
        "frame_sources": frame_sources,
        "horizon_hours": horizon_hours,
        "min_tbb_k": round(float(np.min(all_vals)), 2),
        "max_tbb_k": round(float(np.max(all_vals)), 2),
        "tbb_frames": tbb_frames,
        "cloud_frames": cloud_frames,
        "risk_frames": risk_frames,
        "summaries": summaries,
        "cloud_bins": CLOUD_BINS,
        "cloud_labels": CLOUD_LABELS,
        "cloud_colors": CLOUD_COLORS,
        "risk_bins": RISK_BINS,
        "risk_labels": RISK_LABELS,
        "risk_colors": RISK_COLORS,
    }

    with _CACHE_LOCK:
        if len(_FORECAST_CACHE) > 16:
            _FORECAST_CACHE.clear()
        _FORECAST_CACHE[cache_key] = payload

    return payload


def get_meta() -> Dict[str, Any]:
    """Return metadata about available Himawari models, NetCDF readiness, and scaler."""
    nc_dir, nc_files = _discover_netcdf_files()
    scaler = _load_scaler_params()
    models_info: Dict[str, Any] = {}
    for name, horizon_files in SUPPORTED_MODELS.items():
        all_exist = all((MODELS_DIR / f).exists() for f in horizon_files.values())
        info: Dict[str, Any] = {
            "files": horizon_files,
            "direct_horizons": sorted(int(k) for k in horizon_files.keys()),
            "available": all_exist,
        }
        if all_exist:
            try:
                loaded = _get_horizon_models(name)
                info["window_size"] = max(_get_window_size(m) for m in loaded.values())
            except Exception as exc:
                info["error"] = str(exc)
        models_info[name] = info

    arc = _load_historical_archive()
    return {
        "status": "success",
        "default_model": DEFAULT_MODEL,
        "models": models_info,
        "netcdf_dir": str(nc_dir) if nc_dir else str(DATA_DIR),
        "netcdf_files_found": len(nc_files),
        "archive_available": arc is not None,
        "archive_frames": len(arc["origin_keys"]) if arc is not None else 0,
        "scaler": scaler,
        "bbox": BANDUNG_BBOX,
        "horizons_min": [0, 10, 20, 30, 40, 50, 60],
        "boundary_available": BOUNDARY_PATH.exists(),
    }


def load_bandung_boundary() -> Optional[Dict[str, Any]]:
    """Load Kota Bandung GeoJSON boundary if present."""
    if not BOUNDARY_PATH.exists():
        return None
    return json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))
