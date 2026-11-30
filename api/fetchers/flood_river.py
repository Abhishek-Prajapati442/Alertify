"""Open-Meteo GloFAS Flood river discharge fetcher."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import httpx

from features import compute_discharge_percentile
from .http_client import UpstreamFetchError, fetch_json_with_retry

logger = logging.getLogger("hazardwatch.fetchers.flood_river")

OPEN_METEO_FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"


async def fetch_river_discharge(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    timeout: float = 8.0,
    max_retries: int = 2,
) -> Tuple[Dict[str, Any], str]:
    """Fetch current, forecast, and 92-day historical river discharge via Open-Meteo GloFAS."""
    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "daily": "river_discharge,river_discharge_mean,river_discharge_max",
        "past_days": 92,
        "forecast_days": 7,
    }
    try:
        data = await fetch_json_with_retry(
            client,
            source="open_meteo_flood",
            url=OPEN_METEO_FLOOD_URL,
            params=params,
            timeout=timeout,
            max_retries=max_retries,
        )
        daily = data.get("daily") or {}
        dates: List[str] = daily.get("time") or []
        discharges = [
            float(v) for v in (daily.get("river_discharge") or []) if v is not None
        ]
        raw_series = daily.get("river_discharge") or []

        if not discharges:
            return {
                "discharge_m3s": 0.0,
                "discharge_pct": 50.0,
                "forecast_max_discharge_m3s": 0.0,
            }, "degraded"

        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        split_idx = max(0, len(dates) - 7)
        for idx, d_str in enumerate(dates):
            if d_str >= today_str:
                split_idx = idx
                break

        past_vals = [float(v) for v in raw_series[:split_idx] if v is not None]
        future_vals = [float(v) for v in raw_series[split_idx:] if v is not None]

        current_discharge = (
            future_vals[0]
            if future_vals
            else (past_vals[-1] if past_vals else discharges[-1])
        )
        forecast_max = max(future_vals) if future_vals else current_discharge
        baseline = past_vals if len(past_vals) >= 10 else discharges
        pct = compute_discharge_percentile(max(current_discharge, forecast_max), baseline)

        return {
            "discharge_m3s": round(current_discharge, 2),
            "discharge_pct": pct,
            "forecast_max_discharge_m3s": round(forecast_max, 2),
        }, "ok"
    except UpstreamFetchError as exc:
        logger.warning("Open-Meteo Flood API failed: %s", exc)
        return {
            "discharge_m3s": 0.0,
            "discharge_pct": 50.0,
            "forecast_max_discharge_m3s": 0.0,
        }, "failed"
