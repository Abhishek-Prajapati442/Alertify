"""Open-Meteo Marine fetcher for Sea Surface Temperature (SST)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import httpx
import numpy as np

from features import COASTAL_REFERENCE_POINTS, haversine_vectorized_km
from .http_client import UpstreamFetchError, fetch_json_with_retry

logger = logging.getLogger("hazardwatch.fetchers.marine")

OPEN_METEO_MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"


def _nearest_coastal_point(lat: float, lon: float) -> Tuple[float, float, float]:
    dists = haversine_vectorized_km(
        lat, lon, COASTAL_REFERENCE_POINTS[:, 0], COASTAL_REFERENCE_POINTS[:, 1]
    )
    idx = int(np.argmin(dists))
    return (
        float(COASTAL_REFERENCE_POINTS[idx, 0]),
        float(COASTAL_REFERENCE_POINTS[idx, 1]),
        float(dists[idx]),
    )


async def fetch_marine_sst(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    timeout: float = 8.0,
    max_retries: int = 2,
) -> Tuple[Dict[str, Any], str]:
    """Fetch sea surface temperature from Open-Meteo Marine API.

    If the exact coordinate is slightly inland (within 500 km of coast) and returns null SST,
    queries the nearest coastal point so tropical cyclone potential reflects nearby ocean heat.
    """
    c_lat, c_lon, approx_coast_km = _nearest_coastal_point(lat, lon)
    if approx_coast_km > 550.0:
        return {
            "sst_c": None,
            "is_marine_ocean": False,
            "probe_note": "Inland location (>550 km from ocean); SST skipped.",
        }, "ok"

    async def _query(q_lat: float, q_lon: float) -> Any:
        return await fetch_json_with_retry(
            client,
            source="open_meteo_marine",
            url=OPEN_METEO_MARINE_URL,
            params={
                "latitude": f"{q_lat:.4f}",
                "longitude": f"{q_lon:.4f}",
                "hourly": "sea_surface_temperature",
                "forecast_days": 1,
            },
            timeout=timeout,
            max_retries=max_retries,
        )

    try:
        data = await _query(lat, lon)
        sst_list = [
            float(v)
            for v in ((data.get("hourly") or {}).get("sea_surface_temperature") or [])
            if v is not None
        ]
        if sst_list:
            return {
                "sst_c": round(sst_list[-1], 2),
                "is_marine_ocean": True,
                "probe_note": "Direct marine SST observation",
            }, "ok"

        # If exact land coordinate near coast had null SST, probe nearest coastal point
        coast_data = await _query(c_lat, c_lon)
        coast_sst = [
            float(v)
            for v in ((coast_data.get("hourly") or {}).get("sea_surface_temperature") or [])
            if v is not None
        ]
        if coast_sst:
            return {
                "sst_c": round(coast_sst[-1], 2),
                "is_marine_ocean": False,
                "probe_note": f"Nearest coastal ocean SST ({c_lat:.2f}, {c_lon:.2f})",
            }, "ok"

        return {
            "sst_c": None,
            "is_marine_ocean": False,
            "probe_note": "No marine SST grid value near coordinate",
        }, "degraded"
    except UpstreamFetchError as exc:
        logger.warning("Open-Meteo Marine failed: %s", exc)
        return {
            "sst_c": None,
            "is_marine_ocean": False,
            "probe_note": "Marine SST upstream unavailable",
        }, "failed"
