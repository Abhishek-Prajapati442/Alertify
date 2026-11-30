"""Shared constants, feature definitions, risk thresholds, and human-readable SHAP labels."""

from __future__ import annotations

DISCLAIMER_TEXT = (
    "Educational risk estimate. Not an official warning. "
    "Follow USGS, IMD, NDMA and local authorities."
)

HAZARD_TYPES = ("earthquake", "flood", "cyclone", "landslide")

RISK_LEVEL_BANDS = [
    (15.0, "Very Low"),
    (35.0, "Low"),
    (60.0, "Medium"),
    (80.0, "High"),
    (101.0, "Very High"),
]


def score_to_risk_level(risk_percent: float) -> str:
    """Map a 0-100 risk percentage to a human-readable risk level."""
    clamped = max(0.0, min(100.0, float(risk_percent)))
    for upper, label in RISK_LEVEL_BANDS:
        if clamped < upper:
            return label
    return "Very High"


EARTHQUAKE_FEATURES = [
    "eq_count_30d",
    "eq_count_90d",
    "eq_count_365d",
    "eq_max_mag_365d",
    "eq_mean_depth_365d",
    "eq_total_energy_log10",
    "eq_b_value",
    "eq_days_since_m5",
    "eq_neighbor_count_90d",
    "eq_neighbor_max_mag_365d",
]

FLOOD_FEATURES = [
    "fl_rain_1d_mm",
    "fl_rain_3d_mm",
    "fl_rain_7d_mm",
    "fl_rain_30d_mm",
    "fl_forecast_rain_3d_mm",
    "fl_forecast_rain_7d_mm",
    "fl_soil_moisture",
    "fl_discharge_m3s",
    "fl_discharge_pct",
    "fl_elevation_m",
]

CYCLONE_FEATURES = [
    "cy_sst_c",
    "cy_month_sin",
    "cy_month_cos",
    "cy_basin_code",
    "cy_dist_coast_km",
    "cy_wind_speed_kmh",
    "cy_pressure_hpa",
    "cy_dist_active_storm_km",
    "cy_abs_latitude",
]

LANDSLIDE_FEATURES = [
    "ls_slope_deg",
    "ls_elevation_m",
    "ls_rain_3d_mm",
    "ls_rain_7d_mm",
    "ls_rain_14d_mm",
    "ls_rain_30d_mm",
    "ls_soil_moisture",
    "ls_forecast_rain_3d_mm",
    "ls_forecast_rain_7d_mm",
]

FEATURE_LISTS = {
    "earthquake": EARTHQUAKE_FEATURES,
    "flood": FLOOD_FEATURES,
    "cyclone": CYCLONE_FEATURES,
    "landslide": LANDSLIDE_FEATURES,
}

FEATURE_HUMAN_LABELS = {
    # Earthquake
    "eq_count_30d": "Seismic events in last 30 days",
    "eq_count_90d": "Seismic activity over last 90 days",
    "eq_count_365d": "Annual earthquake count in grid cell",
    "eq_max_mag_365d": "Strongest recent earthquake magnitude",
    "eq_mean_depth_365d": "Average focal depth of nearby quakes",
    "eq_total_energy_log10": "Cumulative seismic energy released",
    "eq_b_value": "Gutenberg-Richter magnitude distribution (b-value)",
    "eq_days_since_m5": "Time elapsed since last M5+ earthquake",
    "eq_neighbor_count_90d": "Seismic activity in neighboring cells (90 days)",
    "eq_neighbor_max_mag_365d": "Strongest earthquake in neighboring cells",
    # Flood
    "fl_rain_1d_mm": "Heavy rainfall in last 24 hours",
    "fl_rain_3d_mm": "Cumulative rainfall in last 3 days",
    "fl_rain_7d_mm": "Heavy rain in last 7 days",
    "fl_rain_30d_mm": "Antecedent rainfall over last 30 days",
    "fl_forecast_rain_3d_mm": "Forecast rainfall over next 3 days",
    "fl_forecast_rain_7d_mm": "Forecast rainfall over next 7 days",
    "fl_soil_moisture": "Elevated soil moisture saturation",
    "fl_discharge_m3s": "Current river discharge volume",
    "fl_discharge_pct": "River discharge vs historical percentile",
    "fl_elevation_m": "Low-lying terrain elevation",
    # Cyclone
    "cy_sst_c": "Warm nearby sea surface temperature",
    "cy_month_sin": "Seasonal tropical cyclone window",
    "cy_month_cos": "Time of year within cyclone season",
    "cy_basin_code": "Active tropical cyclone ocean basin",
    "cy_dist_coast_km": "Proximity to coastline",
    "cy_wind_speed_kmh": "Elevated surface wind speed",
    "cy_pressure_hpa": "Low atmospheric sea-level pressure",
    "cy_dist_active_storm_km": "Distance to nearest active storm alert",
    "cy_abs_latitude": "Latitude within tropical/subtropical belt",
    # Landslide
    "ls_slope_deg": "Steep local terrain slope",
    "ls_elevation_m": "Hillside or mountainous elevation",
    "ls_rain_3d_mm": "Intense 3-day rainfall accumulation",
    "ls_rain_7d_mm": "Heavy rain in last 7 days",
    "ls_rain_14d_mm": "Sustained 14-day rainfall buildup",
    "ls_rain_30d_mm": "Monthly ground-soaking rainfall",
    "ls_soil_moisture": "High soil moisture saturation",
    "ls_forecast_rain_3d_mm": "Forecast rainfall in next 3 days",
    "ls_forecast_rain_7d_mm": "Forecast rainfall in next 7 days",
}

BASIN_NAMES = {
    0: "Inland / Non-Tropical",
    1: "North Atlantic (NA)",
    2: "Eastern North Pacific (EP)",
    3: "Western North Pacific (WP)",
    4: "North Indian Ocean (NI)",
    5: "South Indian Ocean (SI)",
    6: "South Pacific (SP)",
    7: "South Atlantic (SA)",
}
