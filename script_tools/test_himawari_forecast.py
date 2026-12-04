"""Tests for Himawari-9 AI weather forecasting service and Flask endpoints."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _has_real_netcdf() -> bool:
    from weather.himawari import service

    _, files = service._discover_netcdf_files()
    return len(files) > 0


def test_models_load_without_himawari_ai_on_path():
    """All .joblib artifacts must load cleanly with no himawari_AI on sys.path."""
    from weather.himawari import service

    assert not any("himawari_AI" in p for p in sys.path)

    lgb_models = service._get_horizon_models("lightgbm")
    assert set(lgb_models.keys()) == {"10", "30", "60"}
    assert service._get_window_size(lgb_models["10"]) == 19
    assert service._get_window_size(lgb_models["30"]) == 24
    assert service._get_window_size(lgb_models["60"]) == 24

    gb_model = service._get_model("gradient_boosting")
    ann_model = service._get_model("ann")
    assert service._get_window_size(gb_model) == 23
    assert service._get_window_size(ann_model) == 10


def test_h5py_reader_matches_xarray():
    """Direct h5py reader must decode tbb_13 identically to xarray on a real .nc file."""
    xarray = pytest.importorskip("xarray")
    from weather.himawari import service

    _, files = service._discover_netcdf_files()
    if not files:
        pytest.skip("No NetCDF files present on disk (fresh clone)")
    sample_nc = files[-1]

    lats_h5, lons_h5, arr_h5 = service._read_single_nc_tbb13(sample_nc)

    with xarray.open_dataset(sample_nc) as ds:
        sub = ds["tbb_13"].sel(
            latitude=slice(service.BANDUNG_BBOX["south"], service.BANDUNG_BBOX["north"])
            if ds["latitude"].values[0] < ds["latitude"].values[-1]
            else slice(service.BANDUNG_BBOX["north"], service.BANDUNG_BBOX["south"]),
            longitude=slice(service.BANDUNG_BBOX["west"], service.BANDUNG_BBOX["east"]),
        )
        if sub["latitude"].values[0] < sub["latitude"].values[-1]:
            sub = sub.isel(latitude=slice(None, None, -1))
        arr_xr = np.asarray(sub.values, dtype=np.float64)
        if arr_xr.ndim > 2:
            arr_xr = arr_xr[0]

    assert lats_h5.shape == (5,)
    assert lons_h5.shape == (7,)
    assert arr_h5.shape == arr_xr.shape
    assert np.allclose(arr_h5, arr_xr, atol=1e-3)


@pytest.mark.parametrize(
    "model_name,expected_lag,expected_direct",
    [
        ("lightgbm", 24, [10, 30, 60]),
        ("gradient_boosting", 23, [10]),
        ("ann", 10, [10]),
    ],
)
def test_run_forecast_outputs(model_name, expected_lag, expected_direct):
    """run_forecast returns 7 frames (+0..+60 min) with valid shapes, TBB, and classes."""
    from weather.himawari.service import run_forecast

    has_nc = _has_real_netcdf()
    payload = run_forecast(model_name=model_name, force_refresh=True)
    assert payload["status"] == "success"
    assert payload["model"] == model_name
    assert payload["window_size"] == expected_lag
    assert payload["direct_horizons"] == expected_direct
    assert payload["scaler_calibrated"] is True
    assert payload["horizons_min"] == [0, 10, 20, 30, 40, 50, 60]
    assert len(payload["times"]) == 7

    if has_nc:
        assert payload["data_mode"] == "netcdf"
        assert payload["netcdf_files_found"] == 4388
        assert payload["rows"] == 5
        assert payload["cols"] == 7
    else:
        assert payload["data_mode"] == "synthetic_sample"

    n_pixels = payload["rows"] * payload["cols"]
    for frame_idx in range(7):
        tbb = np.asarray(payload["tbb_frames"][frame_idx], dtype=np.float64)
        cloud = np.asarray(payload["cloud_frames"][frame_idx], dtype=np.int32)
        risk = np.asarray(payload["risk_frames"][frame_idx], dtype=np.int32)

        assert tbb.shape == (n_pixels,)
        assert cloud.shape == (n_pixels,)
        assert risk.shape == (n_pixels,)
        assert np.all(np.isfinite(tbb))
        assert np.all((tbb >= 180.0) & (tbb <= 320.0))
        assert set(np.unique(cloud).tolist()).issubset({0, 1, 2})
        assert set(np.unique(risk).tolist()).issubset({0, 1, 2})


def test_flask_himawari_endpoints():
    """Verify /api/weather/himawari/{meta,forecast,boundary} HTTP responses."""
    import app as tenkou_app

    has_nc = _has_real_netcdf()
    client = tenkou_app.app.test_client()

    meta_res = client.get("/api/weather/himawari/meta")
    assert meta_res.status_code == 200
    meta = meta_res.get_json()
    assert meta["status"] == "success"
    assert meta["default_model"] == "lightgbm"
    assert meta["models"]["lightgbm"]["available"] is True
    assert meta["models"]["gradient_boosting"]["available"] is True
    assert meta["models"]["ann"]["available"] is True
    assert meta["boundary_available"] is True
    if has_nc:
        assert meta["netcdf_files_found"] == 4388

    for model_name in ("lightgbm", "gradient_boosting", "ann"):
        res = client.get(f"/api/weather/himawari/forecast?model={model_name}")
        assert res.status_code == 200
        body = res.get_json()
        assert body["status"] == "success"
        assert body["model"] == model_name
        assert body["data_mode"] == ("netcdf" if has_nc else "synthetic_sample")
        assert len(body["tbb_frames"]) == 7

    if has_nc:
        origin_res = client.get("/api/weather/himawari/forecast?model=lightgbm&origin=20251215_1200")
        assert origin_res.status_code == 200
        origin_body = origin_res.get_json()
        assert origin_body["selected_origin"] == "20251215_1200"
        assert origin_body["origin_time"].startswith("2025-12-15T19:00")

    bad_res = client.get("/api/weather/himawari/forecast?model=unknown_model")
    assert bad_res.status_code == 400
    assert bad_res.get_json()["status"] == "error"

    bnd_res = client.get("/api/weather/himawari/boundary")
    assert bnd_res.status_code == 200
    bnd = bnd_res.get_json()
    assert bnd["type"] in ("FeatureCollection", "Feature")

    ext_res = client.get("/api/weather/himawari/forecast?model=lightgbm&steps=36")
    assert ext_res.status_code == 200
    ext = ext_res.get_json()
    assert len(ext["tbb_frames"]) == 37
    assert ext["horizons_min"][-1] == 360
    tbb_ext = np.asarray(ext["tbb_frames"], dtype=np.float64)
    assert np.all(np.isfinite(tbb_ext))
    assert np.all((tbb_ext >= 180.0) & (tbb_ext <= 320.0))
