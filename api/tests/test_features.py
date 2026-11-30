"""Unit tests for the shared hazard_features module imported by both ml/ and api/."""

from __future__ import annotations

import math

import pytest

from features import (
    CYCLONE_FEATURES,
    EARTHQUAKE_FEATURES,
    FLOOD_FEATURES,
    LANDSLIDE_FEATURES,
    build_cyclone_features,
    build_earthquake_features_from_events,
    build_flood_features,
    build_landslide_features,
    compute_b_value,
    compute_discharge_percentile,
    compute_slope_degrees,
    distance_to_coast_km,
    infer_ocean_basin,
    score_to_risk_level,
)


def test_earthquake_features_and_b_value():
    ref_ms = 1_750_000_000_000.0
    ms_day = 86_400_000.0
    events = [
        {"lat": 35.65, "lon": 139.65, "mag": 5.4, "depth_km": 25.0, "time_ms": ref_ms - 10 * ms_day},
        {"lat": 35.70, "lon": 139.70, "mag": 3.2, "depth_km": 15.0, "time_ms": ref_ms - 20 * ms_day},
        {"lat": 35.50, "lon": 139.50, "mag": 4.1, "depth_km": 30.0, "time_ms": ref_ms - 60 * ms_day},
        {"lat": 35.40, "lon": 139.40, "mag": 3.5, "depth_km": 20.0, "time_ms": ref_ms - 200 * ms_day},
        {"lat": 36.10, "lon": 139.80, "mag": 4.8, "depth_km": 40.0, "time_ms": ref_ms - 45 * ms_day},
    ]
    feats = build_earthquake_features_from_events(35.68, 139.69, events, ref_ms)
    assert list(feats.keys()) == EARTHQUAKE_FEATURES
    assert feats["eq_count_30d"] == 2.0
    assert feats["eq_count_90d"] == 3.0
    assert feats["eq_count_365d"] == 4.0
    assert feats["eq_max_mag_365d"] == 5.4
    assert feats["eq_days_since_m5"] == pytest.approx(10.0, abs=0.1)
    assert feats["eq_neighbor_count_90d"] == 1.0
    assert feats["eq_neighbor_max_mag_365d"] == 4.8
    assert 0.4 <= feats["eq_b_value"] <= 2.5

    b_default = compute_b_value([3.0, 3.5])
    assert b_default == 1.0


def test_flood_features_and_percentile():
    history = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    pct = compute_discharge_percentile(85.0, history)
    assert pct == 80.0

    feats = build_flood_features(
        rain_1d_mm=35.0,
        rain_3d_mm=90.0,
        rain_7d_mm=150.0,
        rain_30d_mm=320.0,
        forecast_rain_3d_mm=45.0,
        forecast_rain_7d_mm=80.0,
        soil_moisture=0.42,
        discharge_m3s=450.0,
        discharge_pct=pct,
        elevation_m=22.0,
    )
    assert list(feats.keys()) == FLOOD_FEATURES
    assert feats["fl_rain_7d_mm"] == 150.0
    assert feats["fl_discharge_pct"] == 80.0


def test_cyclone_coast_distance_and_inland_rule():
    # Miami is coastal
    miami_dist = distance_to_coast_km(25.76, -80.19)
    assert miami_dist < 20.0
    assert infer_ocean_basin(25.76, -80.19) == 1

    # Kathmandu is deep inland (>500 km from Bay of Bengal)
    ktm_dist = distance_to_coast_km(27.71, 85.32)
    assert ktm_dist > 500.0

    feats = build_cyclone_features(
        lat=27.71,
        lon=85.32,
        month=10,
        sst_c=29.0,
        wind_speed_kmh=15.0,
        pressure_hpa=1012.0,
    )
    assert list(feats.keys()) == CYCLONE_FEATURES
    assert feats["cy_basin_code"] == 0.0
    assert feats["cy_dist_coast_km"] > 500.0


def test_landslide_slope_and_features():
    slope_flat = compute_slope_degrees(100, 100, 100, 100, 100, lat=23.0)
    assert slope_flat == 0.0

    slope_steep = compute_slope_degrees(1000, 1300, 700, 1050, 950, lat=27.7, step_deg=0.01)
    assert slope_steep > 10.0

    feats = build_landslide_features(
        slope_deg=slope_steep,
        elevation_m=1400.0,
        rain_3d_mm=70.0,
        rain_7d_mm=160.0,
        rain_14d_mm=240.0,
        rain_30d_mm=400.0,
        soil_moisture=0.45,
        forecast_rain_3d_mm=30.0,
        forecast_rain_7d_mm=65.0,
    )
    assert list(feats.keys()) == LANDSLIDE_FEATURES
    assert math.isclose(feats["ls_slope_deg"], slope_steep, rel_tol=1e-4)


def test_score_to_risk_level_bands():
    assert score_to_risk_level(0.0) == "Very Low"
    assert score_to_risk_level(14.9) == "Very Low"
    assert score_to_risk_level(25.0) == "Low"
    assert score_to_risk_level(45.0) == "Medium"
    assert score_to_risk_level(68.0) == "High"
    assert score_to_risk_level(92.0) == "Very High"
