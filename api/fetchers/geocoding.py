"""Geocoding fetcher using Open-Meteo Geocoding API with optional OpenWeather fallback."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import httpx

from .http_client import UpstreamFetchError, fetch_json_with_retry

logger = logging.getLogger("hazardwatch.fetchers.geocoding")

OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPENWEATHER_GEOCODE_URL = "https://api.openweathermap.org/geo/1.0/direct"


async def search_places(
    client: httpx.AsyncClient,
    query: str,
    limit: int = 6,
    timeout: float = 8.0,
    max_retries: int = 2,
    openweather_api_key: str = "",
) -> Tuple[List[Dict[str, Any]], str]:
    """Search candidate places for `query`. Returns (results, status)."""
    cleaned = query.strip()
    if not cleaned:
        return [], "ok"

    try:
        payload = await fetch_json_with_retry(
            client,
            source="open_meteo_geocoding",
            url=OPEN_METEO_GEOCODE_URL,
            params={"name": cleaned, "count": limit, "language": "en", "format": "json"},
            timeout=timeout,
            max_retries=max_retries,
        )
        raw_results = payload.get("results") or []
        candidates = [
            {
                "name": str(item.get("name", cleaned)),
                "country": str(item.get("country") or item.get("country_code") or "Unknown"),
                "lat": float(item["latitude"]),
                "lon": float(item["longitude"]),
                "admin1": item.get("admin1"),
                "population": item.get("population"),
            }
            for item in raw_results
            if item.get("latitude") is not None and item.get("longitude") is not None
        ]
        return candidates, "ok"
    except UpstreamFetchError as exc:
        logger.warning("Open-Meteo geocoding failed: %s", exc)
        if openweather_api_key:
            try:
                ow_results = await fetch_json_with_retry(
                    client,
                    source="openweather_geocoding",
                    url=OPENWEATHER_GEOCODE_URL,
                    params={"q": cleaned, "limit": limit, "appid": openweather_api_key},
                    timeout=timeout,
                    max_retries=1,
                )
                candidates = [
                    {
                        "name": str(item.get("name", cleaned)),
                        "country": str(item.get("country", "Unknown")),
                        "lat": float(item["lat"]),
                        "lon": float(item["lon"]),
                        "admin1": item.get("state"),
                        "population": None,
                    }
                    for item in (ow_results or [])
                    if item.get("lat") is not None and item.get("lon") is not None
                ]
                return candidates, "degraded"
            except UpstreamFetchError as ow_exc:
                logger.warning("OpenWeather geocoding fallback also failed: %s", ow_exc)
        return [], "failed"
