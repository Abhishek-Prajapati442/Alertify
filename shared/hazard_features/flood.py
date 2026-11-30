"""Flood feature builder shared between ML training and live API inference."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .constants import FLOOD_FEATURES


def compute_discharge_percentile(
    current_discharge: float,
    historical_discharges: Sequence[float],
) -> float:
    """Return percentile (0-100) of `current_discharge` relative to historical series."""
    valid = [float(x) for x in historical_discharges if x is not None and np.isfinite(x)]
    if not valid:
        return 50.0
    arr = np.asarray(valid, dtype=np.float64)
    pct = float(np.mean(arr <= float(current_discharge)) * 100.0)
    return round(max(0.0, min(100.0, pct)), 2)


def build_flood_features(
    rain_1d_mm: float,
    rain_3d_mm: float,
    rain_7d_mm: float,
    rain_30d_mm: float,
    forecast_rain_3d_mm: float,
    forecast_rain_7d_mm: float,
    soil_moisture: float,
    discharge_m3s: float,
    discharge_pct: float,
    elevation_m: float,
) -> Dict[str, float]:
    """Build canonical flood feature dict matching FLOOD_FEATURES order."""
    raw = {
        "fl_rain_1d_mm": round(max(0.0, float(rain_1d_mm)), 3),
        "fl_rain_3d_mm": round(max(0.0, float(rain_3d_mm)), 3),
        "fl_rain_7d_mm": round(max(0.0, float(rain_7d_mm)), 3),
        "fl_rain_30d_mm": round(max(0.0, float(rain_30d_mm)), 3),
        "fl_forecast_rain_3d_mm": round(max(0.0, float(forecast_rain_3d_mm)), 3),
        "fl_forecast_rain_7d_mm": round(max(0.0, float(forecast_rain_7d_mm)), 3),
        "fl_soil_moisture": round(max(0.0, min(1.0, float(soil_moisture))), 4),
        "fl_discharge_m3s": round(max(0.0, float(discharge_m3s)), 3),
        "fl_discharge_pct": round(max(0.0, min(100.0, float(discharge_pct))), 2),
        "fl_elevation_m": round(float(elevation_m), 2),
    }
    return {k: raw[k] for k in FLOOD_FEATURES}
