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
import types
from typing import Any, Dict, List, Optional, Tuple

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
    }
}

WIB = timezone(timedelta(hours=7))
_ORIGIN_RE = re.compile(r"(\d{8})_(\d{4})")

_MODEL_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_LOADED_MODELS: Dict[Tuple[str, str], Any] = {}
_FORECAST_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}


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


def _load_joblib_with_shim(model_path: Path) -> Any:
    """Load a ``himawari_AI`` joblib artifact without ``himawari_AI`` on ``sys.path``."""
    shim_models = types.ModuleType("models")
    shim_models.__path__ = []  # mark as package so submodule imports work
    shim_base = types.ModuleType("models.base")
    shim_ann = types.ModuleType("models.ann")
    shim_gb = types.ModuleType("models.gradient_boosting")
    shim_lgb = types.ModuleType("models.lightgbm_model")

    shim_base.BaseModel = _BaseModelShim  # type: ignore[attr-defined]
    shim_ann.ANNModel = _ANNModelShim  # type: ignore[attr-defined]
    shim_gb.GradientBoostingModel = _GradientBoostingModelShim  # type: ignore[attr-defined]
    shim_lgb.LightGBMModel = _LightGBMModelShim  # type: ignore[attr-defined]

    shim_models.base = shim_base  # type: ignore[attr-defined]
    shim_models.ann = shim_ann  # type: ignore[attr-defined]
    shim_models.gradient_boosting = shim_gb  # type: ignore[attr-defined]
    shim_models.lightgbm_model = shim_lgb  # type: ignore[attr-defined]

    shims = {
        "models": shim_models,
        "models.base": shim_base,
        "models.ann": shim_ann,
        "models.gradient_boosting": shim_gb,
        "models.lightgbm_model": shim_lgb,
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
    """Read expected lag count from the wrapped scikit-learn / LightGBM estimator."""
    inner = getattr(model, "_model", model)
    return int(getattr(inner, "n_features_in_", 23))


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


def run_forecast(
    model_name: str = DEFAULT_MODEL,
    origin: Optional[str] = None,
    steps: int = MAX_ROLLOUT_STEPS,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Run +10..+(steps*10) min Himawari-9 ``tbb_13`` forecast and classification.

    Uses direct multi-horizon models when available (e.g. ``lightgbm`` at
    +10/+30/+60 min) and iterative 10-min rollout for intermediate/extended steps.
    """
    steps = max(1, min(MAX_ALLOWED_STEPS, int(steps)))
    horizon_models = _get_horizon_models(model_name)
    max_window = max(_get_window_size(m) for m in horizon_models.values())
    scaler = _load_scaler_params()

    nc_result = _load_netcdf_window(max_window, origin=origin)
    if nc_result is not None:
        frames_3d, bbox, rows, cols, step_deg, origin_iso, token, file_count, available_origins = nc_result
        data_mode = "netcdf"
    else:
        frames_3d, bbox, rows, cols, step_deg, origin_iso, token, file_count, available_origins = (
            _generate_synthetic_window(max_window)
        )
        data_mode = "synthetic_sample"

    cache_key = (model_name, data_mode, f"{token}:{steps}:{scaler['mean']}:{scaler['std']}")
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

    # 10-min rollout state for intermediate or single-horizon steps
    model_10 = horizon_models["10"]
    w10 = _get_window_size(model_10)
    rollout_window = obs_scaled[:, -w10:].copy()

    bias = float(scaler["bias"])
    step_bias = scaler["step_bias"]
    direct_horizons = sorted(int(k) for k in horizon_models.keys())

    for step_idx in range(steps):
        lead_min = (step_idx + 1) * NATIVE_INTERVAL_MINUTES
        lead_key = str(lead_min)
        step_bias_val = float(step_bias[step_idx]) if step_idx < len(step_bias) else 0.0

        # Always advance 10-min rollout state so intermediate steps stay continuous
        pred_10_scaled = np.asarray(model_10.predict(rollout_window), dtype=np.float64).ravel()
        pred_10_scaled = pred_10_scaled + bias + step_bias_val
        rollout_window[:, :-1] = rollout_window[:, 1:]
        rollout_window[:, -1] = pred_10_scaled

        if lead_key in horizon_models and lead_key != "10":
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
        tbb_frames.append([round(float(v), 2) for v in pred_k])
        cloud_frames.append(c_idx.tolist())
        risk_frames.append(r_idx.tolist())
        summaries.append(_summarize_frame(pred_k, c_idx, r_idx))

    all_vals = np.asarray(tbb_frames, dtype=np.float64)
    selected_origin_key = token.split(":")[0] if data_mode == "netcdf" else ""
    payload: Dict[str, Any] = {
        "status": "success",
        "model": model_name,
        "window_size": max_window,
        "direct_horizons": direct_horizons,
        "eval_summary": EVAL_SUMMARIES.get(model_name),
        "data_mode": data_mode,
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

    return {
        "status": "success",
        "default_model": DEFAULT_MODEL,
        "models": models_info,
        "netcdf_dir": str(nc_dir) if nc_dir else str(DATA_DIR),
        "netcdf_files_found": len(nc_files),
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
