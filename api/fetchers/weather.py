"""Open-Meteo Weather Forecast + Historical (past_days) fetcher with optional OpenWeather fallback."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import httpx

from .http_client import UpstreamFetchError, fetch_json_with_retry

logger = logging.getLogger("hazardwatch.fetchers.weather")

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENWEATHER_CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


async def fetch_weather_summary(
    client: httpx.AsyncClient,
    lat: float,
    lon: float,
    timeout: float = 8.0,
    max_retries: int = 2,
    openweather_api_key: str = "",
) -> Tuple[Dict[str, Any], str]:
    """Fetch past 30-day rainfall, 7-day forecast, soil moisture, wind, and pressure."""
    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "daily": "precipitation_sum,wind_speed_10m_max",
        "hourly": "soil_moisture_0_to_7cm,pressure_msl,wind_speed_10m",
        "current": "precipitation,wind_speed_10m,surface_pressure,pressure_msl",
        "past_days": 30,
        "forecast_days": 7,
        "timezone": "UTC",
    }

    try:
        data = await fetch_json_with_retry(
            client,
            source="open_meteo_weather",
            url=OPEN_METEO_FORECAST_URL,
            params=params,
            timeout=timeout,
            max_retries=max_retries,
        )
        daily = data.get("daily") or {}
        dates: List[str] = daily.get("time") or []
        precip_daily = [_safe_float(v, 0.0) for v in (daily.get("precipitation_sum") or [])]
        wind_daily = [_safe_float(v, 0.0) for v in (daily.get("wind_speed_10m_max") or [])]

        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        split_idx = len(dates) - 7 if len(dates) >= 7 else len(dates)
        for idx, d_str in enumerate(dates):
            if d_str >= today_str:
                split_idx = idx
                break

        past_precip = precip_daily[:split_idx]
        future_precip = precip_daily[split_idx : split_idx + 7]
        future_dates = dates[split_idx : split_idx + 7]

        # Pad if fewer than expected
        rain_1d = past_precip[-1] if len(past_precip) >= 1 else 0.0
        rain_3d = sum(past_precip[-3:]) if past_precip else 0.0
        rain_7d = sum(past_precip[-7:]) if past_precip else 0.0
        rain_14d = sum(past_precip[-14:]) if past_precip else 0.0
        rain_30d = sum(past_precip[-30:]) if past_precip else 0.0

        forecast_3d = sum(future_precip[:3]) if future_precip else 0.0
        forecast_7d = sum(future_precip[:7]) if future_precip else 0.0

        hourly = data.get("hourly") or {}
        hourly_times: List[str] = hourly.get("time") or []
        soil_vals = hourly.get("soil_moisture_0_to_7cm") or []
        pressure_vals = hourly.get("pressure_msl") or []
        wind_vals = hourly.get("wind_speed_10m") or []

        # Pick nearest non-null hourly values around current time
        now_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H")
        current_hour_idx = max(0, len(hourly_times) - 7 * 24)
        for idx, ts in enumerate(hourly_times):
            if ts[:13] >= now_prefix:
                current_hour_idx = idx
                break

        def _nearest_non_null(arr: List[Any], start_idx: int, default: float) -> float:
            for offset in range(0, min(48, len(arr))):
                for candidate in (start_idx - offset, start_idx + offset):
                    if 0 <= candidate < len(arr) and arr[candidate] is not None:
                        return _safe_float(arr[candidate], default)
            valid = [_safe_float(v, default) for v in arr if v is not None]
            return valid[-1] if valid else default

        current_block = data.get("current") or {}
        soil_moisture = _nearest_non_null(soil_vals, current_hour_idx, 0.25)
        pressure_hpa = _safe_float(
            current_block.get("pressure_msl") or current_block.get("surface_pressure"),
            _nearest_non_null(pressure_vals, current_hour_idx, 1013.0),
        )
        wind_current = _safe_float(
            current_block.get("wind_speed_10m"),
            _nearest_non_null(wind_vals, current_hour_idx, 12.0),
        )
        max_forecast_wind = max(wind_daily[split_idx : split_idx + 7] or [wind_current])

        return {
            "rain_1d_mm": round(rain_1d, 2),
            "rain_3d_mm": round(rain_3d, 2),
            "rain_7d_mm": round(rain_7d, 2),
            "rain_14d_mm": round(rain_14d, 2),
            "rain_30d_mm": round(rain_30d, 2),
            "forecast_rain_3d_mm": round(forecast_3d, 2),
            "forecast_rain_7d_mm": round(forecast_7d, 2),
            "soil_moisture": round(soil_moisture, 4),
            "wind_speed_kmh": round(max(wind_current, max_forecast_wind * 0.7), 2),
            "pressure_hpa": round(pressure_hpa, 2),
            "forecast_daily": [
                {"date": d, "rain_mm": round(r, 2)}
                for d, r in zip(future_dates, future_precip)
            ],
        }, "ok"
    except UpstreamFetchError as exc:
        logger.warning("Open-Meteo weather failed: %s", exc)
        if openweather_api_key:
            try:
                ow = await fetch_json_with_retry(
                    client,
                    source="openweather_current",
                    url=OPENWEATHER_CURRENT_URL,
                    params={"lat": lat, "lon": lon, "appid": openweather_api_key, "units": "metric"},
                    timeout=timeout,
                    max_retries=1,
                )
                rain_1h = _safe_float((ow.get("rain") or {}).get("1h"), 0.0)
                wind_kmh = _safe_float((ow.get("wind") or {}).get("speed"), 3.0) * 3.6
                pressure = _safe_float((ow.get("main") or {}).get("pressure"), 1013.0)
                return {
                    "rain_1d_mm": round(rain_1h * 6.0, 2),
                    "rain_3d_mm": round(rain_1h * 10.0, 2),
                    "rain_7d_mm": round(rain_1h * 14.0, 2),
                    "rain_14d_mm": round(rain_1h * 18.0, 2),
                    "rain_30d_mm": round(rain_1h * 25.0, 2),
                    "forecast_rain_3d_mm": 0.0,
                    "forecast_rain_7d_mm": 0.0,
                    "soil_moisture": 0.25,
                    "wind_speed_kmh": round(wind_kmh, 2),
                    "pressure_hpa": round(pressure, 2),
                    "forecast_daily": [],
                }, "degraded"
            except UpstreamFetchError as ow_exc:
                logger.warning("OpenWeather fallback failed: %s", ow_exc)

        return {
            "rain_1d_mm": 0.0,
            "rain_3d_mm": 0.0,
            "rain_7d_mm": 0.0,
            "rain_14d_mm": 0.0,
            "rain_30d_mm": 0.0,
            "forecast_rain_3d_mm": 0.0,
            "forecast_rain_7d_mm": 0.0,
            "soil_moisture": 0.25,
            "wind_speed_kmh": 12.0,
            "pressure_hpa": 1013.0,
            "forecast_daily": [],
        }, "failed"
