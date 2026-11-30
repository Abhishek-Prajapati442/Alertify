"""Geospatial helpers shared across training and live inference."""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np

EARTH_RADIUS_KM = 6371.0088

# Curated global coastline / ocean-margin reference points (lat, lon).
# Used for fast, dependency-free coastline distance approximation in both ml/ and api/.
COASTAL_REFERENCE_POINTS = np.array(
    [
        # South Asia & Indian Ocean
        [21.65, 87.52], [20.90, 86.95], [19.80, 85.83], [17.69, 83.22],
        [15.90, 80.70], [13.08, 80.28], [10.76, 79.84], [8.08, 77.55],
        [9.93, 76.26], [12.91, 74.85], [15.49, 73.82], [19.07, 72.87],
        [21.64, 69.60], [23.02, 70.22], [24.86, 67.00], [25.12, 62.32],
        [21.95, 91.80], [22.34, 91.83], [16.80, 94.30], [12.45, 98.60],
        [6.93, 79.85], [8.58, 81.21], [4.17, 73.51], [11.62, 92.73],
        # East & Southeast Asia
        [1.35, 103.82], [3.14, 101.30], [6.44, 100.20], [13.55, 100.60],
        [10.77, 106.70], [16.05, 108.22], [20.84, 106.68], [22.30, 114.17],
        [24.48, 118.09], [26.07, 119.53], [31.23, 121.47], [36.06, 120.38],
        [38.91, 121.61], [37.45, 126.70], [35.18, 129.07], [33.59, 130.40],
        [34.69, 135.50], [35.68, 139.69], [38.27, 140.98], [43.06, 141.35],
        [26.21, 127.68], [25.04, 121.56], [22.62, 120.30], [14.59, 120.98],
        [10.31, 123.89], [7.07, 125.61], [-6.20, 106.84], [-7.25, 112.75],
        [-8.65, 115.22], [-5.14, 119.43], [1.47, 124.84], [5.98, 116.07],
        # Australia & Pacific
        [-12.46, 130.84], [-16.92, 145.77], [-19.26, 146.81], [-27.47, 153.03],
        [-33.87, 151.21], [-37.81, 144.96], [-34.93, 138.60], [-31.95, 115.86],
        [-20.73, 116.85], [-17.96, 122.24], [-36.85, 174.76], [-41.29, 174.78],
        [-18.14, 178.44], [-17.53, -149.57], [21.31, -157.86], [13.44, 144.79],
        # North & Central America & Caribbean
        [25.76, -80.19], [24.56, -81.78], [27.95, -82.46], [30.33, -81.66],
        [32.08, -81.09], [35.23, -75.53], [36.85, -75.98], [40.71, -74.01],
        [42.36, -71.06], [44.65, -63.57], [29.95, -90.07], [29.30, -94.80],
        [25.90, -97.50], [22.24, -97.86], [19.17, -96.13], [21.16, -86.85],
        [18.47, -69.93], [18.47, -66.11], [23.11, -82.37], [17.97, -76.79],
        [13.10, -59.61], [10.65, -61.52], [14.63, -90.51], [16.85, -99.82],
        [20.65, -105.23], [23.25, -106.42], [32.72, -117.16], [34.05, -118.24],
        [37.77, -122.42], [45.52, -123.94], [47.61, -122.33], [49.28, -123.12],
        [57.05, -135.33], [61.22, -149.90],
        # South America
        [10.96, -74.78], [10.48, -66.90], [6.80, -58.16], [-1.45, -48.50],
        [-3.73, -38.52], [-8.05, -34.88], [-12.97, -38.50], [-22.91, -43.17],
        [-27.59, -48.55], [-34.90, -56.16], [-38.00, -57.55], [-45.86, -67.50],
        [-53.16, -70.91], [-41.47, -72.94], [-33.05, -71.62], [-18.48, -70.31],
        [-12.05, -77.14], [-2.19, -79.89], [3.89, -77.07],
        # Africa & Middle East
        [35.89, -5.32], [33.57, -7.59], [27.15, -13.20], [14.72, -17.47],
        [6.45, 3.39], [4.05, 9.70], [-4.32, 11.86], [-8.84, 13.23],
        [-22.96, 14.51], [-33.92, 18.42], [-29.86, 31.02], [-25.97, 32.57],
        [-19.84, 34.84], [-18.14, 49.40], [-25.03, 46.99], [-6.79, 39.21],
        [-4.04, 39.67], [2.05, 45.32], [11.59, 43.15], [15.55, 32.53],
        [21.49, 39.19], [31.20, 29.92], [36.80, 10.18], [36.75, 3.04],
        [25.20, 55.27], [23.59, 58.38], [12.78, 45.02],
        # Europe & Mediterranean
        [38.72, -9.14], [43.36, -8.41], [48.39, -4.49], [51.51, -0.13],
        [53.41, -3.00], [55.95, -3.19], [53.35, -6.26], [51.92, 4.48],
        [53.55, 9.99], [55.68, 12.57], [59.91, 10.75], [60.39, 5.32],
        [60.17, 24.94], [59.33, 18.07], [41.39, 2.17], [43.30, 5.37],
        [40.85, 14.27], [45.44, 12.32], [37.98, 23.73], [41.01, 28.98],
        [44.43, 33.52],
    ],
    dtype=np.float64,
)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two lat/lon points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def haversine_vectorized_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Vectorized great-circle distance in kilometers."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = phi2 - phi1
    dlambda = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def distance_to_coast_km(lat: float, lon: float, is_marine_ocean: bool = False) -> float:
    """Approximate distance in km from (lat, lon) to the nearest ocean coastline.

    If `is_marine_ocean` is True (e.g. Open-Meteo Marine returned valid SST at this point
    or it's over open ocean), returns 0.0 when within 150 km of coast or over sea.
    Otherwise uses the minimum Haversine distance to the global coastal reference set.
    """
    dists = haversine_vectorized_km(
        lat,
        lon,
        COASTAL_REFERENCE_POINTS[:, 0],
        COASTAL_REFERENCE_POINTS[:, 1],
    )
    min_dist = float(np.min(dists))
    if is_marine_ocean and min_dist < 200.0:
        return 0.0
    return round(min_dist, 2)


def batch_distance_to_coast_km(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Vectorized approximate coastline distance in km for arrays of lat/lon."""
    lats = np.asarray(lats, dtype=np.float64)[:, None]
    lons = np.asarray(lons, dtype=np.float64)[:, None]
    coast_lats = COASTAL_REFERENCE_POINTS[:, 0][None, :]
    coast_lons = COASTAL_REFERENCE_POINTS[:, 1][None, :]
    dists = haversine_vectorized_km(lats, lons, coast_lats, coast_lons)
    return np.min(dists, axis=1)


def infer_ocean_basin(lat: float, lon: float) -> int:
    """Map coordinates to standard IBTrACS ocean basin integer codes.

    0=Inland/Extra-tropical/None, 1=NA, 2=EP, 3=WP, 4=NI, 5=SI, 6=SP, 7=SA.
    """
    if abs(lat) > 50.0:
        return 0
    if lat >= 0.0:
        if -100.0 <= lon <= 0.0:
            return 1  # North Atlantic
        if -180.0 <= lon < -100.0:
            return 2  # Eastern Pacific
        if 100.0 <= lon <= 180.0:
            return 3  # Western Pacific
        if 45.0 <= lon < 100.0:
            return 4  # North Indian
        return 0
    # Southern Hemisphere
    if 30.0 <= lon < 135.0:
        return 5  # South Indian
    if 135.0 <= lon <= 180.0 or -180.0 <= lon < -120.0:
        return 6  # South Pacific
    if -70.0 <= lon <= 20.0:
        return 7  # South Atlantic
    return 0


def compute_slope_degrees(
    elev_center: float,
    elev_north: float,
    elev_south: float,
    elev_east: float,
    elev_west: float,
    lat: float,
    step_deg: float = 0.01,
) -> float:
    """Compute terrain slope in degrees from 4-neighbor elevation finite differences."""
    dy_m = 2.0 * step_deg * 111_320.0
    cos_lat = max(0.15, math.cos(math.radians(lat)))
    dx_m = 2.0 * step_deg * 111_320.0 * cos_lat

    dz_dx = (elev_east - elev_west) / dx_m
    dz_dy = (elev_north - elev_south) / dy_m
    # Also incorporate max single-sided gradient so sharp ridges near center aren't zeroed out
    half_dx = dx_m / 2.0
    half_dy = dy_m / 2.0
    max_single_grad = max(
        abs(elev_north - elev_center) / half_dy,
        abs(elev_south - elev_center) / half_dy,
        abs(elev_east - elev_center) / half_dx,
        abs(elev_west - elev_center) / half_dx,
    )
    central_grad = math.hypot(dz_dx, dz_dy)
    grad = max(central_grad, 0.75 * max_single_grad)
    return round(math.degrees(math.atan(grad)), 3)


def grid_cell(lat: float, lon: float) -> Tuple[int, int]:
    """Return 1-degree (floor(lat), floor(lon)) cell tuple."""
    return int(math.floor(lat)), int(math.floor(lon))


def neighbor_cells(cell_lat: int, cell_lon: int) -> Iterable[Tuple[int, int]]:
    """Yield the 8 surrounding 1-degree grid cells (wrapping longitude at -180/180)."""
    for dlat in (-1, 0, 1):
        for dlon in (-1, 0, 1):
            if dlat == 0 and dlon == 0:
                continue
            nlat = cell_lat + dlat
            if nlat < -90 or nlat > 89:
                continue
            nlon = ((cell_lon + dlon + 180) % 360) - 180
            yield (nlat, nlon)
