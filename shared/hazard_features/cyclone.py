"""Cyclone feature builder shared between ML training and live API inference."""

from __future__ import annotations

import math
from typing import Dict

from .constants import CYCLONE_FEATURES
from .geo import distance_to_coast_km, infer_ocean_basin

INLAND_CYCLONE_THRESHOLD_KM = 500.0


def build_cyclone_features(
    lat: float,
    lon: float,
    month: int,
    sst_c: float | None,
    wind_speed_kmh: float,
    pressure_hpa: float,
    dist_active_storm_km: float = 5000.0,
    dist_coast_km: float | None = None,
    is_marine_ocean: bool = False,
) -> Dict[str, float]:
    """Build canonical cyclone feature dict matching CYCLONE_FEATURES order."""
    if dist_coast_km is None:
        dist_coast_km = distance_to_coast_km(lat, lon, is_marine_ocean=is_marine_ocean)

    basin = infer_ocean_basin(lat, lon)
    if dist_coast_km > INLAND_CYCLONE_THRESHOLD_KM:
        basin = 0

    angle = 2.0 * math.pi * (max(1, min(12, int(month))) / 12.0)
    effective_sst = float(sst_c) if sst_c is not None else 20.0
    if dist_coast_km > INLAND_CYCLONE_THRESHOLD_KM:
        effective_sst = min(effective_sst, 18.0)

    raw = {
        "cy_sst_c": round(effective_sst, 2),
        "cy_month_sin": round(math.sin(angle), 5),
        "cy_month_cos": round(math.cos(angle), 5),
        "cy_basin_code": float(basin),
        "cy_dist_coast_km": round(max(0.0, float(dist_coast_km)), 2),
        "cy_wind_speed_kmh": round(max(0.0, float(wind_speed_kmh)), 2),
        "cy_pressure_hpa": round(max(850.0, min(1060.0, float(pressure_hpa))), 2),
        "cy_dist_active_storm_km": round(max(0.0, min(5000.0, float(dist_active_storm_km))), 2),
        "cy_abs_latitude": round(abs(float(lat)), 4),
    }
    return {k: raw[k] for k in CYCLONE_FEATURES}
