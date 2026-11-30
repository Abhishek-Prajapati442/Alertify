"""Single-source feature engineering re-export from shared/hazard_features."""

from __future__ import annotations

import sys
from pathlib import Path

_CANDIDATES = [
    Path(__file__).resolve().parents[2] / "shared",  # monorepo: hazard-ai/shared
    Path(__file__).resolve().parents[1] / "shared",  # docker: /app/shared
]

for _cand in _CANDIDATES:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from hazard_features import (  # noqa: E402, F401
    BASIN_NAMES,
    COASTAL_REFERENCE_POINTS,
    CYCLONE_FEATURES,
    DISCLAIMER_TEXT,
    EARTHQUAKE_FEATURES,
    FEATURE_HUMAN_LABELS,
    FEATURE_LISTS,
    FLOOD_FEATURES,
    HAZARD_TYPES,
    INLAND_CYCLONE_THRESHOLD_KM,
    LANDSLIDE_FEATURES,
    batch_distance_to_coast_km,
    build_cyclone_features,
    build_earthquake_features_from_events,
    build_flood_features,
    build_landslide_features,
    compute_b_value,
    compute_discharge_percentile,
    compute_seismic_energy_log10,
    compute_slope_degrees,
    distance_to_coast_km,
    grid_cell,
    haversine_km,
    haversine_vectorized_km,
    infer_ocean_basin,
    neighbor_cells,
    score_to_risk_level,
)
