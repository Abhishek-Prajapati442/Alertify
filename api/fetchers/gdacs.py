"""GDACS active disaster alerts fetcher (GeoJSON API with RSS XML fallback)."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import httpx

from features import haversine_km
from .http_client import UpstreamFetchError, fetch_json_with_retry, fetch_text_with_retry

logger = logging.getLogger("hazardwatch.fetchers.gdacs")

GDACS_SEARCH_URL = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"
GDACS_RSS_URL = "https://www.gdacs.org/xml/rss.xml"

EVENT_TYPE_MAP = {
    "TC": "Cyclone",
    "FL": "Flood",
    "EQ": "Earthquake",
    "LS": "Landslide",
    "VO": "Volcano",
    "DR": "Drought",
    "WF": "Wildfire",
}


def _parse_gdacs_geojson(
    payload: Dict[str, Any],
    ref_lat: float,
    ref_lon: float,
) -> List[Dict[str, Any]]:
    alerts: List[Dict[str, Any]] = []
    for feat in payload.get("features") or []:
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or []
        lon = float(coords[0]) if len(coords) >= 2 and coords[0] is not None else None
        lat = float(coords[1]) if len(coords) >= 2 and coords[1] is not None else None
        dist = haversine_km(ref_lat, ref_lon, lat, lon) if (lat is not None and lon is not None) else None

        ev_code = str(props.get("eventtype") or "").upper()
        hazard_name = EVENT_TYPE_MAP.get(ev_code, ev_code or "Disaster")
        event_id = str(props.get("eventid") or props.get("glide") or len(alerts))
        alert_level = str(props.get("alertlevel") or "Green")
        title = str(props.get("name") or props.get("description") or f"GDACS {hazard_name}")
        url = (props.get("url") or {}).get("report") if isinstance(props.get("url"), dict) else props.get("url")

        alerts.append(
            {
                "event_id": event_id,
                "event_code": ev_code,
                "hazard_type": hazard_name,
                "title": title,
                "alert_level": alert_level,
                "lat": lat,
                "lon": lon,
                "distance_km": round(dist, 2) if dist is not None else None,
                "url": str(url) if url else None,
            }
        )
    return alerts


def _parse_gdacs_rss(xml_text: str, ref_lat: float, ref_lon: float) -> List[Dict[str, Any]]:
    alerts: List[Dict[str, Any]] = []
    root = ET.fromstring(xml_text)
    ns = {
        "gdacs": "http://www.gdacs.org",
        "geo": "http://www.w3.org/2003/01/geo/wgs84_pos#",
    }
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "GDACS Alert").strip()
        link = (item.findtext("link") or "").strip() or None
        ev_code = (item.findtext("gdacs:eventtype", namespaces=ns) or "").strip().upper()
        event_id = (item.findtext("gdacs:eventid", namespaces=ns) or title[:24]).strip()
        alert_level = (item.findtext("gdacs:alertlevel", namespaces=ns) or "Green").strip()
        lat_txt = item.findtext("geo:lat", namespaces=ns)
        lon_txt = item.findtext("geo:long", namespaces=ns)
        lat = float(lat_txt) if lat_txt else None
        lon = float(lon_txt) if lon_txt else None
        dist = haversine_km(ref_lat, ref_lon, lat, lon) if (lat is not None and lon is not None) else None
        alerts.append(
            {
                "event_id": event_id,
                "event_code": ev_code,
                "hazard_type": EVENT_TYPE_MAP.get(ev_code, ev_code or "Disaster"),
                "title": title,
                "alert_level": alert_level,
                "lat": lat,
                "lon": lon,
                "distance_km": round(dist, 2) if dist is not None else None,
                "url": link,
            }
        )
    return alerts


async def fetch_gdacs_alerts(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    timeout: float = 8.0,
    max_retries: int = 2,
) -> Tuple[Dict[str, Any], str]:
    """Fetch active GDACS alerts globally and find nearest tropical cyclone + nearby alerts."""
    now = datetime.now(timezone.utc)
    from_date = (now - timedelta(days=14)).strftime("%Y-%m-%d")
    to_date = now.strftime("%Y-%m-%d")

    alerts: List[Dict[str, Any]] = []
    status = "ok"

    try:
        payload = await fetch_json_with_retry(
            client,
            source="gdacs_api",
            url=GDACS_SEARCH_URL,
            params={
                "fromDate": from_date,
                "toDate": to_date,
                "alertlevel": "Green;Orange;Red",
                "eventlist": "EQ;TC;FL;LS",
            },
            timeout=timeout,
            max_retries=max_retries,
        )
        alerts = _parse_gdacs_geojson(payload or {}, lat, lon)
    except UpstreamFetchError as exc:
        logger.warning("GDACS GeoJSON API failed (%s); falling back to RSS", exc)
        try:
            rss_text = await fetch_text_with_retry(
                client,
                source="gdacs_rss",
                url=GDACS_RSS_URL,
                timeout=timeout,
                max_retries=1,
            )
            alerts = _parse_gdacs_rss(rss_text, lat, lon)
            status = "degraded"
        except Exception as rss_exc:
            logger.warning("GDACS RSS fallback failed: %s", rss_exc)
            return {
                "active_alerts": [],
                "nearby_alerts": [],
                "dist_active_storm_km": 5000.0,
            }, "failed"

    tc_dists = [
        a["distance_km"]
        for a in alerts
        if a["event_code"] == "TC" and a["distance_km"] is not None
    ]
    dist_active_storm = min(tc_dists) if tc_dists else 5000.0

    # Return alerts within 1500 km (or top 15 closest with coordinates) for map & context
    with_coords = [a for a in alerts if a["distance_km"] is not None]
    with_coords.sort(key=lambda x: x["distance_km"])
    nearby = [a for a in with_coords if a["distance_km"] <= 1500.0][:15]
    if not nearby:
        nearby = with_coords[:10]

    return {
        "active_alerts": nearby,
        "total_global_alerts": len(alerts),
        "dist_active_storm_km": round(min(5000.0, dist_active_storm), 2),
    }, status
