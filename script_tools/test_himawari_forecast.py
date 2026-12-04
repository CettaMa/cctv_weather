"""Tests for Himawari-9 AI weather forecasting service and Buah Batu realtime dummy API."""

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

    for m_name in ("xgboost", "catboost"):
        m_dict = service._get_horizon_models(m_name)
        assert set(m_dict.keys()) == {"10", "30", "60"}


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
def test_run_forecast_realtime_dummy_outputs(model_name, expected_lag, expected_direct):
    """Default run_forecast runs in realtime_dummy mode backed by historical archive."""
    from weather.himawari.service import ARCHIVE_PATH, run_forecast

    payload = run_forecast(model_name=model_name, force_refresh=True)
    assert payload["status"] == "success"
    assert payload["model"] == model_name
    assert payload["window_size"] == expected_lag
    assert payload["direct_horizons"] == expected_direct
    assert payload["scaler_calibrated"] is True
    assert payload["horizons_min"] == [0, 10, 20, 30, 40, 50, 60]
    assert len(payload["times"]) == 7

    if ARCHIVE_PATH.exists():
        assert payload["data_mode"] == "realtime_dummy"
        assert payload["selected_origin"] == "realtime"
        assert payload["dummy_source_time"]
        assert payload["rows"] == 5
        assert payload["cols"] == 7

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


def test_flask_himawari_and_buahbatu_realtime_endpoints():
    """Verify Himawari and Buah Batu realtime_dummy endpoints."""
    import app as tenkou_app
    from weather.himawari.service import ARCHIVE_PATH

    has_nc = _has_real_netcdf()
    has_arc = ARCHIVE_PATH.exists()
    client = tenkou_app.app.test_client()

    meta_res = client.get("/api/weather/himawari/meta")
    assert meta_res.status_code == 200
    meta = meta_res.get_json()
    assert meta["status"] == "success"
    assert meta["default_model"] == "lightgbm"
    assert meta["archive_available"] is has_arc
    assert meta["models"]["lightgbm"]["available"] is True
    assert meta["models"]["gradient_boosting"]["available"] is True
    assert meta["models"]["ann"]["available"] is True
    assert meta["boundary_available"] is True

    for model_name in ("lightgbm", "gradient_boosting", "ann"):
        res = client.get(f"/api/weather/himawari/forecast?model={model_name}")
        assert res.status_code == 200
        body = res.get_json()
        assert body["status"] == "success"
        assert body["model"] == model_name
        if has_arc:
            assert body["data_mode"] == "realtime_dummy"
        assert len(body["tbb_frames"]) == 7

    if has_nc or has_arc:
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

    # Buah Batu Traffic realtime_dummy endpoint
    bb_meta = client.get("/api/buahbatu/forecast/meta").get_json()
    assert bb_meta["realtime_supported"] is True

    bb_rt_res = client.get("/api/buahbatu/forecast?asal=realtime")
    assert bb_rt_res.status_code == 200
    bb_rt = bb_rt_res.get_json()
    assert bb_rt["status"] == "success"
    assert bb_rt["data_mode"] == "realtime_dummy"
    assert bb_rt["dummy_source_asal"]
    assert len(bb_rt["pred"]["menjauhi"]["flow"]) == 72
    assert len(bb_rt["pred"]["mendekati"]["flow"]) == 72
    off = bb_rt["offset_asal"]
    assert all(v is None for v in bb_rt["seri"]["flow_menjauhi"][off + 1:])

    # 72h hybrid weather (0-6h Himawari-9 AI + 6-72h Open-Meteo / fallback)
    hw_72 = client.get("/api/weather/himawari/forecast?model=lightgbm&horizon_hours=72")
    assert hw_72.status_code == 200
    hw_72_body = hw_72.get_json()
    assert len(hw_72_body["tbb_frames"]) == 103
    assert hw_72_body["horizons_min"][-1] == 4320
    assert hw_72_body["frame_sources"][0] == "observed"
    assert all(s == "himawari_ai" for s in hw_72_body["frame_sources"][1:37])
    assert all(s in ("open_meteo", "open_meteo_fallback") for s in hw_72_body["frame_sources"][37:])

    # 72h hybrid traffic (0-24h forecasting + 24-72h historical seasonal profile)
    bb_72 = client.get("/api/buahbatu/forecast?asal=realtime&horizon_hours=72")
    assert bb_72.status_code == 200
    bb_72_body = bb_72.get_json()
    assert len(bb_72_body["horizons_min"]) == 205
    assert bb_72_body["horizons_min"][-1] == 4320
    assert len(bb_72_body["pred"]["menjauhi"]["flow"]) == 204
    assert bb_72_body["source_tiers"][0] == "observed"
    assert bb_72_body["source_tiers"][72] == "forecast_lgbm"
    assert bb_72_body["source_tiers"][73] == "forecast_1d"
    assert bb_72_body["source_tiers"][108] == "forecast_1d"
    assert bb_72_body["source_tiers"][109] == "historical_3d"
    assert bb_72_body["source_tiers"][-1] == "historical_3d"

    # Explicit model_horizon & source_mode checks (XGBoost 30m, CatBoost 60m, Open-Meteo only, Model AI only)
    xgb_30 = client.get("/api/weather/himawari/forecast?model=xgboost&horizon_hours=6&model_horizon=30&source_mode=model").get_json()
    assert xgb_30["status"] == "success"
    assert xgb_30["model"] == "xgboost"
    assert xgb_30["model_horizon"] == "30"
    assert xgb_30["horizons_min"][:3] == [0, 30, 60]
    assert xgb_30["horizons_min"][-1] == 360

    cat_60 = client.get("/api/weather/himawari/forecast?model=catboost&horizon_hours=6&model_horizon=60&source_mode=model").get_json()
    assert cat_60["status"] == "success"
    assert cat_60["model"] == "catboost"
    assert cat_60["model_horizon"] == "60"
    assert cat_60["horizons_min"] == [0, 60, 120, 180, 240, 300, 360]

    om_only = client.get("/api/weather/himawari/forecast?model=lightgbm&horizon_hours=72&source_mode=open_meteo").get_json()
    assert om_only["status"] == "success"
    assert len(om_only["tbb_frames"]) == 73
    assert all(s in ("open_meteo", "open_meteo_fallback") for s in om_only["frame_sources"][1:])

    # Traffic source modes: historical & forecast
    bb_hist = client.get("/api/buahbatu/forecast?asal=realtime&horizon_hours=72&traffic_source=historical").get_json()
    assert bb_hist["traffic_source"] == "historical"
    assert all(t == "historical_3d" for t in bb_hist["source_tiers"][1:])

    bb_fcst = client.get("/api/buahbatu/forecast?asal=realtime&horizon_hours=72&traffic_source=forecast").get_json()
    assert bb_fcst["traffic_source"] == "forecast"
    assert bb_fcst["source_tiers"][-1] == "forecast_1d"

    # 1h (12 steps x 5m) default UI horizon checks
    bb_1h = client.get("/api/buahbatu/forecast?asal=realtime&horizon_hours=1").get_json()
    assert bb_1h["horizon_hours"] == 1
    assert bb_1h["horizons_min"] == [i * 5 for i in range(13)]
    assert len(bb_1h["pred"]["menjauhi"]["flow"]) == 12
    assert len(bb_1h["source_tiers"]) == 13
    assert all(t == "forecast_lgbm" for t in bb_1h["source_tiers"][1:])

    hw_1h = client.get("/api/weather/himawari/forecast?model=lightgbm&horizon_hours=1").get_json()
    assert hw_1h["status"] == "success"
    assert hw_1h["horizons_min"][-1] == 60
    assert hw_1h["horizons_min"] == [0, 10, 20, 30, 40, 50, 60]
