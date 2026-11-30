"""Earthquake feature builder shared between ML training and live API inference."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List

import numpy as np

from .constants import EARTHQUAKE_FEATURES
from .geo import grid_cell, haversine_km, neighbor_cells


def compute_b_value(magnitudes: Iterable[float], min_mag: float = 2.5) -> float:
    """Maximum-likelihood Gutenberg-Richter b-value estimate (Aki-Utsu formula)."""
    mags = [float(m) for m in magnitudes if m is not None and float(m) >= min_mag]
    if len(mags) < 5:
        return 1.0
    mean_mag = sum(mags) / len(mags)
    denom = math.log(10.0) * max(0.05, mean_mag - (min_mag - 0.05))
    b_val = 1.0 / denom
    return round(max(0.4, min(2.5, b_val)), 4)


def compute_seismic_energy_log10(magnitudes: Iterable[float]) -> float:
    """Compute log10(1 + sum(10^(1.5*M + 4.8))) seismic energy in Joules."""
    total_energy = 0.0
    for m in magnitudes:
        if m is None:
            continue
        mag = max(0.0, min(9.8, float(m)))
        total_energy += 10.0 ** (1.5 * mag + 4.8)
    return round(math.log10(1.0 + total_energy), 4)


def build_earthquake_features_from_events(
    lat: float,
    lon: float,
    events: List[Dict[str, Any]],
    reference_time_ms: float,
) -> Dict[str, float]:
    """Compute the canonical earthquake feature dict from catalog events.

    Each event dict should contain: `lat`, `lon`, `mag`, `depth_km`, `time_ms`.
    Uses 1x1 deg grid cell + 8 neighbors, plus 100 km radius for M5+ recency.
    """
    c_lat, c_lon = grid_cell(lat, lon)
    neigh_set = set(neighbor_cells(c_lat, c_lon))

    ms_per_day = 86_400_000.0
    cell_30: List[Dict[str, Any]] = []
    cell_90: List[Dict[str, Any]] = []
    cell_365: List[Dict[str, Any]] = []
    neigh_90: List[Dict[str, Any]] = []
    neigh_365: List[Dict[str, Any]] = []
    days_since_m5 = 3650.0

    for ev in events:
        ev_time = float(ev.get("time_ms", 0.0))
        age_days = (reference_time_ms - ev_time) / ms_per_day
        if age_days < 0.0 or age_days > 3650.0:
            continue

        ev_lat = float(ev["lat"])
        ev_lon = float(ev["lon"])
        mag = float(ev.get("mag") or 0.0)
        ev_cell = grid_cell(ev_lat, ev_lon)

        if mag >= 5.0:
            dist = haversine_km(lat, lon, ev_lat, ev_lon)
            if dist <= 150.0 or ev_cell == (c_lat, c_lon) or ev_cell in neigh_set:
                if age_days < days_since_m5:
                    days_since_m5 = age_days

        if age_days > 365.0:
            continue

        if ev_cell == (c_lat, c_lon):
            cell_365.append(ev)
            if age_days <= 90.0:
                cell_90.append(ev)
            if age_days <= 30.0:
                cell_30.append(ev)
        elif ev_cell in neigh_set:
            neigh_365.append(ev)
            if age_days <= 90.0:
                neigh_90.append(ev)

    mags_365 = [float(e.get("mag") or 0.0) for e in cell_365]
    depths_365 = [
        float(e["depth_km"])
        for e in cell_365
        if e.get("depth_km") is not None and not math.isnan(float(e["depth_km"]))
    ]
    neigh_mags_365 = [float(e.get("mag") or 0.0) for e in neigh_365]

    features = {
        "eq_count_30d": float(len(cell_30)),
        "eq_count_90d": float(len(cell_90)),
        "eq_count_365d": float(len(cell_365)),
        "eq_max_mag_365d": round(max(mags_365), 2) if mags_365 else 0.0,
        "eq_mean_depth_365d": round(float(np.mean(depths_365)), 2) if depths_365 else 35.0,
        "eq_total_energy_log10": compute_seismic_energy_log10(mags_365),
        "eq_b_value": compute_b_value(mags_365 + neigh_mags_365),
        "eq_days_since_m5": round(days_since_m5, 2),
        "eq_neighbor_count_90d": float(len(neigh_90)),
        "eq_neighbor_max_mag_365d": round(max(neigh_mags_365), 2) if neigh_mags_365 else 0.0,
    }
    return {k: features[k] for k in EARTHQUAKE_FEATURES}
