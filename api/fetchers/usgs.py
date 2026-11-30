"""USGS FDSN earthquake catalog fetcher."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import httpx

from features import haversine_km
from .http_client import fetch_json_with_retry

logger = logging.getLogger("hazardwatch.fetchers.usgs")

USGS_FDSN_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"


def _parse_usgs_features(
    features: List[Dict[str, Any]],
    ref_lat: float,
    ref_lon: float,
) -> List[Dict[str, Any]]:
    parsed: List[Dict[str, Any]] = []
    for feat in features:
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        lon = float(coords[0])
        lat = float(coords[1])
        depth_km = float(coords[2]) if len(coords) > 2 and coords[2] is not None else 10.0
        mag = props.get("mag")
        time_ms = props.get("time")
        if mag is None or time_ms is None:
            continue
        dist_km = haversine_km(ref_lat, ref_lon, lat, lon)
        ts_sec = float(time_ms) / 1000.0
        time_iso = datetime.fromtimestamp(ts_sec, tz=timezone.utc).isoformat()
        parsed.append(
            {
                "id": str(feat.get("id") or f"{lat:.2f}_{lon:.2f}_{int(time_ms)}"),
                "lat": lat,
                "lon": lon,
                "mag": float(mag),
                "depth_km": max(0.0, depth_km),
                "time_ms": float(time_ms),
                "time_iso": time_iso,
                "place": str(props.get("place") or "Nearby region"),
                "distance_km": round(dist_km, 2),
            }
        )
    return parsed


async def fetch_usgs_earthquakes(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    timeout: float = 8.0,
    max_retries: int = 2,
) -> Tuple[Dict[str, Any], str]:
    """Fetch 365-day M2.5+ earthquakes within 250 km and 10-year M5+ within 150 km."""
    now = datetime.now(timezone.utc)
    start_365 = (now - timedelta(days=365)).strftime("%Y-%m-%dT%H:%M:%S")
    start_10y = (now - timedelta(days=3650)).strftime("%Y-%m-%dT%H:%M:%S")
    end_str = now.strftime("%Y-%m-%dT%H:%M:%S")

    params_365 = {
        "format": "geojson",
        "starttime": start_365,
        "endtime": end_str,
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "maxradiuskm": 250,
        "minmagnitude": 2.5,
        "limit": 500,
        "orderby": "time",
    }
    params_m5 = {
        "format": "geojson",
        "starttime": start_10y,
        "endtime": end_str,
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "maxradiuskm": 150,
        "minmagnitude": 5.0,
        "limit": 50,
        "orderby": "time",
    }

    events_365: List[Dict[str, Any]] = []
    events_m5: List[Dict[str, Any]] = []
    status = "ok"

    res_365, res_m5 = await asyncio.gather(
        fetch_json_with_retry(
            client, "usgs_fdsn_365d", USGS_FDSN_URL, params=params_365, timeout=timeout, max_retries=max_retries
        ),
        fetch_json_with_retry(
            client, "usgs_fdsn_m5", USGS_FDSN_URL, params=params_m5, timeout=timeout, max_retries=max_retries
        ),
        return_exceptions=True,
    )

    if isinstance(res_365, Exception):
        logger.warning("USGS 365d query failed: %s", res_365)
        status = "degraded"
    else:
        events_365 = _parse_usgs_features((res_365 or {}).get("features") or [], lat, lon)

    if isinstance(res_m5, Exception):
        logger.warning("USGS 10y M5+ query failed: %s", res_m5)
        status = "failed" if status == "degraded" else "degraded"
    else:
        events_m5 = _parse_usgs_features((res_m5 or {}).get("features") or [], lat, lon)

    if isinstance(res_365, Exception) and isinstance(res_m5, Exception):
        return {
            "events": [],
            "recent_earthquakes": [],
            "count_30d_100km": 0,
            "max_mag_365d": 0.0,
        }, "failed"

    # Merge deduplicated events by id
    by_id: Dict[str, Dict[str, Any]] = {}
    for ev in events_365 + events_m5:
        by_id[ev["id"]] = ev
    merged = sorted(by_id.values(), key=lambda x: x["time_ms"], reverse=True)

    cutoff_30d = (now - timedelta(days=30)).timestamp() * 1000.0
    cutoff_90d = (now - timedelta(days=90)).timestamp() * 1000.0

    recent_for_map = [
        ev for ev in merged if ev["time_ms"] >= cutoff_90d and ev["distance_km"] <= 200.0
    ][:30]
    count_30d_100km = sum(
        1 for ev in merged if ev["time_ms"] >= cutoff_30d and ev["distance_km"] <= 100.0
    )
    mags_365 = [ev["mag"] for ev in events_365]

    return {
        "events": merged,
        "recent_earthquakes": recent_for_map,
        "count_30d_100km": count_30d_100km,
        "max_mag_365d": max(mags_365) if mags_365 else 0.0,
        "reference_time_ms": now.timestamp() * 1000.0,
    }, status
