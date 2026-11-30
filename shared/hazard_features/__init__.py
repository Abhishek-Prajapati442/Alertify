"""Shared feature engineering package for HazardWatch AI / Alertify."""

from .constants import (
    BASIN_NAMES,
    CYCLONE_FEATURES,
    DISCLAIMER_TEXT,
    EARTHQUAKE_FEATURES,
    FEATURE_HUMAN_LABELS,
    FEATURE_LISTS,
    FLOOD_FEATURES,
    HAZARD_TYPES,
    LANDSLIDE_FEATURES,
    score_to_risk_level,
)
from .cyclone import INLAND_CYCLONE_THRESHOLD_KM, build_cyclone_features
from .earthquake import (
    build_earthquake_features_from_events,
    compute_b_value,
    compute_seismic_energy_log10,
)
from .flood import build_flood_features, compute_discharge_percentile
from .geo import (
    COASTAL_REFERENCE_POINTS,
    batch_distance_to_coast_km,
    compute_slope_degrees,
    distance_to_coast_km,
    grid_cell,
    haversine_km,
    haversine_vectorized_km,
    infer_ocean_basin,
    neighbor_cells,
)
from .landslide import build_landslide_features

__all__ = [
    "BASIN_NAMES",
    "COASTAL_REFERENCE_POINTS",
    "CYCLONE_FEATURES",
    "DISCLAIMER_TEXT",
    "EARTHQUAKE_FEATURES",
    "FEATURE_HUMAN_LABELS",
    "FEATURE_LISTS",
    "FLOOD_FEATURES",
    "HAZARD_TYPES",
    "INLAND_CYCLONE_THRESHOLD_KM",
    "LANDSLIDE_FEATURES",
    "batch_distance_to_coast_km",
    "build_cyclone_features",
    "build_earthquake_features_from_events",
    "build_flood_features",
    "build_landslide_features",
    "compute_b_value",
    "compute_discharge_percentile",
    "compute_seismic_energy_log10",
    "compute_slope_degrees",
    "distance_to_coast_km",
    "grid_cell",
    "haversine_km",
    "haversine_vectorized_km",
    "infer_ocean_basin",
    "neighbor_cells",
    "score_to_risk_level",
]
