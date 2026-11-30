"""Open-Meteo Elevation fetcher with 4-neighbor slope calculation."""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import httpx

from features import compute_slope_degrees
from .http_client import UpstreamFetchError, fetch_json_with_retry

logger = logging.getLogger("hazardwatch.fetchers.elevation")

OPEN_METEO_ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"


async def fetch_elevation_and_slope(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    timeout: float = 8.0,
    max_retries: int = 2,
    step_deg: float = 0.01,
) -> Tuple[Dict[str, float], str]:
    """Fetch center + N/S/E/W elevations in one batch call and compute slope in degrees."""
    n_lat = min(89.9, lat + step_deg)
    s_lat = max(-89.9, lat - step_deg)
    e_lon = lon + step_deg
    w_lon = lon - step_deg

    lats = f"{lat:.5f},{n_lat:.5f},{s_lat:.5f},{lat:.5f},{lat:.5f}"
    lons = f"{lon:.5f},{lon:.5f},{lon:.5f},{e_lon:.5f},{w_lon:.5f}"

    try:
        data = await fetch_json_with_retry(
            client,
            source="open_meteo_elevation",
            url=OPEN_METEO_ELEVATION_URL,
            params={"latitude": lats, "longitude": lons},
            timeout=timeout,
            max_retries=max_retries,
        )
        elevs = data.get("elevation") or []
        if len(elevs) < 5 or elevs[0] is None:
            return {"elevation_m": 100.0, "slope_deg": 2.0}, "degraded"

        c, n, s, e, w = [float(x if x is not None else elevs[0]) for x in elevs[:5]]
        slope = compute_slope_degrees(c, n, s, e, w, lat=lat, step_deg=step_deg)
        return {"elevation_m": round(c, 2), "slope_deg": slope}, "ok"
    except UpstreamFetchError as exc:
        logger.warning("Open-Meteo Elevation failed: %s", exc)
        return {"elevation_m": 100.0, "slope_deg": 2.0}, "failed"
