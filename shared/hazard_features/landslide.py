"""Landslide feature builder shared between ML training and live API inference."""

from __future__ import annotations

from typing import Dict

from .constants import LANDSLIDE_FEATURES


def build_landslide_features(
    slope_deg: float,
    elevation_m: float,
    rain_3d_mm: float,
    rain_7d_mm: float,
    rain_14d_mm: float,
    rain_30d_mm: float,
    soil_moisture: float,
    forecast_rain_3d_mm: float,
    forecast_rain_7d_mm: float,
) -> Dict[str, float]:
    """Build canonical landslide feature dict matching LANDSLIDE_FEATURES order."""
    raw = {
        "ls_slope_deg": round(max(0.0, min(85.0, float(slope_deg))), 3),
        "ls_elevation_m": round(float(elevation_m), 2),
        "ls_rain_3d_mm": round(max(0.0, float(rain_3d_mm)), 3),
        "ls_rain_7d_mm": round(max(0.0, float(rain_7d_mm)), 3),
        "ls_rain_14d_mm": round(max(0.0, float(rain_14d_mm)), 3),
        "ls_rain_30d_mm": round(max(0.0, float(rain_30d_mm)), 3),
        "ls_soil_moisture": round(max(0.0, min(1.0, float(soil_moisture))), 4),
        "ls_forecast_rain_3d_mm": round(max(0.0, float(forecast_rain_3d_mm)), 3),
        "ls_forecast_rain_7d_mm": round(max(0.0, float(forecast_rain_7d_mm)), 3),
    }
    return {k: raw[k] for k in LANDSLIDE_FEATURES}
