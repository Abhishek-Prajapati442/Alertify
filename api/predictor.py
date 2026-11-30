"""End-to-end async multi-hazard prediction orchestrator."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List

import httpx

from config import Settings
from features import (
    BASIN_NAMES,
    DISCLAIMER_TEXT,
    INLAND_CYCLONE_THRESHOLD_KM,
    build_cyclone_features,
    build_earthquake_features_from_events,
    build_flood_features,
    build_landslide_features,
)
from fetchers import (
    fetch_elevation_and_slope,
    fetch_gdacs_alerts,
    fetch_marine_sst,
    fetch_river_discharge,
    fetch_usgs_earthquakes,
    fetch_weather_summary,
)
from models import ModelRegistry


def _confidence_note(
    hazard: str,
    dep_statuses: Dict[str, str],
    is_demo_model: bool,
    extra_note: str = "",
) -> str:
    failed = [k for k, v in dep_statuses.items() if v == "failed"]
    degraded = [k for k, v in dep_statuses.items() if v == "degraded"]
    parts: List[str] = []

    if failed:
        parts.append(f"Reduced confidence: upstream source(s) unavailable ({', '.join(failed)}).")
    elif degraded:
        parts.append(f"Moderate confidence: fallback/partial data from {', '.join(degraded)}.")
    else:
        parts.append("Live upstream observations retrieved normally.")

    if is_demo_model:
        parts.append("Scored with demo fallback model (see About the Model).")
    if extra_note:
        parts.append(extra_note)
    return " ".join(parts)


async def generate_prediction(
    client: httpx.AsyncClient,
    settings: Settings,
    registry: ModelRegistry,
    location: Dict[str, Any],
) -> Dict[str, Any]:
    """Fetch all live sources concurrently, build shared features, and run ML + SHAP inference."""
    lat = float(location["lat"])
    lon = float(location["lon"])
    timeout = settings.request_timeout_seconds
    retries = settings.max_retries

    (
        (usgs_data, usgs_status),
        (weather_data, weather_status),
        (river_data, river_status),
        (elev_data, elev_status),
        (marine_data, marine_status),
        (gdacs_data, gdacs_status),
    ) = await asyncio.gather(
        fetch_usgs_earthquakes(client, lat, lon, timeout=timeout, max_retries=retries),
        fetch_weather_summary(
            client,
            lat,
            lon,
            timeout=timeout,
            max_retries=retries,
            openweather_api_key=settings.openweather_api_key,
        ),
        fetch_river_discharge(client, lat, lon, timeout=timeout, max_retries=retries),
        fetch_elevation_and_slope(client, lat, lon, timeout=timeout, max_retries=retries),
        fetch_marine_sst(client, lat, lon, timeout=timeout, max_retries=retries),
        fetch_gdacs_alerts(client, lat, lon, timeout=timeout, max_retries=retries),
    )

    now = datetime.now(timezone.utc)
    ref_ms = float(usgs_data.get("reference_time_ms") or now.timestamp() * 1000.0)

    # 1. Earthquake features (probabilistic M5+ within 100 km in next 30 days)
    eq_feats = build_earthquake_features_from_events(
        lat=lat,
        lon=lon,
        events=usgs_data.get("events") or [],
        reference_time_ms=ref_ms,
    )

    # 2. Flood features (7-day risk)
    fl_feats = build_flood_features(
        rain_1d_mm=weather_data["rain_1d_mm"],
        rain_3d_mm=weather_data["rain_3d_mm"],
        rain_7d_mm=weather_data["rain_7d_mm"],
        rain_30d_mm=weather_data["rain_30d_mm"],
        forecast_rain_3d_mm=weather_data["forecast_rain_3d_mm"],
        forecast_rain_7d_mm=weather_data["forecast_rain_7d_mm"],
        soil_moisture=weather_data["soil_moisture"],
        discharge_m3s=river_data["discharge_m3s"],
        discharge_pct=river_data["discharge_pct"],
        elevation_m=elev_data["elevation_m"],
    )

    # 3. Cyclone features (7-day track risk; inland >500km -> Very Low)
    cy_feats = build_cyclone_features(
        lat=lat,
        lon=lon,
        month=now.month,
        sst_c=marine_data.get("sst_c"),
        wind_speed_kmh=weather_data["wind_speed_kmh"],
        pressure_hpa=weather_data["pressure_hpa"],
        dist_active_storm_km=gdacs_data["dist_active_storm_km"],
        is_marine_ocean=bool(marine_data.get("is_marine_ocean", False)),
    )

    # 4. Landslide features (7-day risk)
    ls_feats = build_landslide_features(
        slope_deg=elev_data["slope_deg"],
        elevation_m=elev_data["elevation_m"],
        rain_3d_mm=weather_data["rain_3d_mm"],
        rain_7d_mm=weather_data["rain_7d_mm"],
        rain_14d_mm=weather_data["rain_14d_mm"],
        rain_30d_mm=weather_data["rain_30d_mm"],
        soil_moisture=weather_data["soil_moisture"],
        forecast_rain_3d_mm=weather_data["forecast_rain_3d_mm"],
        forecast_rain_7d_mm=weather_data["forecast_rain_7d_mm"],
    )

    # Inference + SHAP explanations
    eq_pct, eq_lvl, eq_factors = registry.predict_hazard("earthquake", eq_feats)
    fl_pct, fl_lvl, fl_factors = registry.predict_hazard("flood", fl_feats)
    cy_pct, cy_lvl, cy_factors = registry.predict_hazard("cyclone", cy_feats)
    ls_pct, ls_lvl, ls_factors = registry.predict_hazard("landslide", ls_feats)

    hazard_metrics = (registry.metrics.get("hazards") or {})
    eq_demo = bool((hazard_metrics.get("earthquake") or {}).get("is_demo_model", registry.demo_mode))
    fl_demo = bool((hazard_metrics.get("flood") or {}).get("is_demo_model", registry.demo_mode))
    cy_demo = bool((hazard_metrics.get("cyclone") or {}).get("is_demo_model", registry.demo_mode))
    ls_demo = bool((hazard_metrics.get("landslide") or {}).get("is_demo_model", registry.demo_mode))

    inland_note = (
        f"Inland location ({cy_feats['cy_dist_coast_km']:.0f} km from coast > 500 km threshold)."
        if cy_feats["cy_dist_coast_km"] > INLAND_CYCLONE_THRESHOLD_KM
        else ""
    )

    # 7-day forecast timeline for flood & landslide
    forecast_timeline: List[Dict[str, Any]] = []
    daily_fc = weather_data.get("forecast_daily") or []
    cum_fc_rain = 0.0
    for day_idx, day_item in enumerate(daily_fc[:7]):
        day_rain = float(day_item.get("rain_mm", 0.0))
        cum_fc_rain += day_rain
        # Propagate rolling soil moisture & river response across the 7-day window
        sm_proj = min(0.58, weather_data["soil_moisture"] + 0.0012 * cum_fc_rain)
        q_proj = river_data["discharge_m3s"] * (1.0 + 0.008 * cum_fc_rain)
        q_pct_proj = min(100.0, river_data["discharge_pct"] + 0.15 * cum_fc_rain)

        fl_day_feats = build_flood_features(
            rain_1d_mm=day_rain,
            rain_3d_mm=weather_data["rain_3d_mm"] + min(cum_fc_rain, day_rain * 2.5),
            rain_7d_mm=weather_data["rain_7d_mm"] + cum_fc_rain,
            rain_30d_mm=weather_data["rain_30d_mm"] + cum_fc_rain,
            forecast_rain_3d_mm=max(day_rain, weather_data["forecast_rain_3d_mm"] * (1.0 - 0.1 * day_idx)),
            forecast_rain_7d_mm=max(cum_fc_rain, weather_data["forecast_rain_7d_mm"]),
            soil_moisture=sm_proj,
            discharge_m3s=q_proj,
            discharge_pct=q_pct_proj,
            elevation_m=elev_data["elevation_m"],
        )
        ls_day_feats = build_landslide_features(
            slope_deg=elev_data["slope_deg"],
            elevation_m=elev_data["elevation_m"],
            rain_3d_mm=weather_data["rain_3d_mm"] + min(cum_fc_rain, day_rain * 2.5),
            rain_7d_mm=weather_data["rain_7d_mm"] + cum_fc_rain,
            rain_14d_mm=weather_data["rain_14d_mm"] + cum_fc_rain,
            rain_30d_mm=weather_data["rain_30d_mm"] + cum_fc_rain,
            soil_moisture=sm_proj,
            forecast_rain_3d_mm=max(day_rain, weather_data["forecast_rain_3d_mm"] * (1.0 - 0.1 * day_idx)),
            forecast_rain_7d_mm=max(cum_fc_rain, weather_data["forecast_rain_7d_mm"]),
        )
        d_fl_pct, _, _ = registry.predict_hazard("flood", fl_day_feats)
        d_ls_pct, _, _ = registry.predict_hazard("landslide", ls_day_feats)
        forecast_timeline.append(
            {
                "date": day_item["date"],
                "flood_risk_percent": d_fl_pct,
                "landslide_risk_percent": d_ls_pct,
                "forecast_rain_mm": round(day_rain, 1),
            }
        )

    nearby_alerts = gdacs_data.get("active_alerts") or []
    recent_eq = [
        {
            "id": e["id"],
            "mag": round(float(e["mag"]), 1),
            "place": e["place"],
            "depth_km": round(float(e["depth_km"]), 1),
            "lat": e["lat"],
            "lon": e["lon"],
            "distance_km": e["distance_km"],
            "time_iso": e["time_iso"],
        }
        for e in (usgs_data.get("recent_earthquakes") or [])
    ]

    data_sources_status = {
        "usgs_earthquakes": usgs_status,
        "open_meteo_weather": weather_status,
        "open_meteo_flood": river_status,
        "open_meteo_elevation": elev_status,
        "open_meteo_marine": marine_status,
        "gdacs_alerts": gdacs_status,
    }

    basin_label = BASIN_NAMES.get(int(cy_feats["cy_basin_code"]), "Inland / Non-Tropical")

    return {
        "location": {
            "name": str(location["name"]),
            "country": str(location.get("country") or "Unknown"),
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "elevation": round(float(elev_data["elevation_m"]), 1),
        },
        "generated_at": now.isoformat(),
        "disclaimer": DISCLAIMER_TEXT,
        "hazards": {
            "earthquake": {
                "risk_percent": eq_pct,
                "risk_level": eq_lvl,
                "horizon_note": "Probabilistic M5+ seismic risk estimate within 100 km over next 30 days (not an earthquake prediction).",
                "confidence_note": _confidence_note(
                    "earthquake", {"usgs_earthquakes": usgs_status}, eq_demo
                ),
                "top_factors": eq_factors,
                "live_context": {
                    "quakes_30d_100km": usgs_data.get("count_30d_100km", 0),
                    "quakes_365d_cell": int(eq_feats["eq_count_365d"]),
                    "max_mag_365d": eq_feats["eq_max_mag_365d"],
                    "days_since_m5": eq_feats["eq_days_since_m5"],
                    "b_value_estimate": eq_feats["eq_b_value"],
                },
            },
            "flood": {
                "risk_percent": fl_pct,
                "risk_level": fl_lvl,
                "horizon_note": "Estimated flood risk over the next 7 days.",
                "confidence_note": _confidence_note(
                    "flood",
                    {
                        "open_meteo_weather": weather_status,
                        "open_meteo_flood": river_status,
                        "open_meteo_elevation": elev_status,
                    },
                    fl_demo,
                ),
                "top_factors": fl_factors,
                "live_context": {
                    "rain_7d_mm": weather_data["rain_7d_mm"],
                    "forecast_rain_7d_mm": weather_data["forecast_rain_7d_mm"],
                    "river_discharge_m3s": river_data["discharge_m3s"],
                    "discharge_percentile": river_data["discharge_pct"],
                    "soil_moisture": weather_data["soil_moisture"],
                },
            },
            "cyclone": {
                "risk_percent": cy_pct,
                "risk_level": cy_lvl,
                "horizon_note": "Estimated tropical cyclone track risk within ~300 km over next 7 days.",
                "confidence_note": _confidence_note(
                    "cyclone",
                    {
                        "open_meteo_weather": weather_status,
                        "open_meteo_marine": marine_status,
                        "gdacs_alerts": gdacs_status,
                    },
                    cy_demo,
                    extra_note=inland_note,
                ),
                "top_factors": cy_factors,
                "live_context": {
                    "ocean_basin": basin_label,
                    "distance_to_coast_km": cy_feats["cy_dist_coast_km"],
                    "sea_surface_temp_c": marine_data.get("sst_c"),
                    "wind_speed_kmh": weather_data["wind_speed_kmh"],
                    "pressure_hpa": weather_data["pressure_hpa"],
                    "nearest_active_storm_km": gdacs_data["dist_active_storm_km"],
                },
            },
            "landslide": {
                "risk_percent": ls_pct,
                "risk_level": ls_lvl,
                "horizon_note": "Estimated rainfall-triggered landslide risk within ~10 km over next 7 days.",
                "confidence_note": _confidence_note(
                    "landslide",
                    {
                        "open_meteo_weather": weather_status,
                        "open_meteo_elevation": elev_status,
                    },
                    ls_demo,
                ),
                "top_factors": ls_factors,
                "live_context": {
                    "slope_deg": elev_data["slope_deg"],
                    "elevation_m": elev_data["elevation_m"],
                    "rain_7d_mm": weather_data["rain_7d_mm"],
                    "rain_30d_mm": weather_data["rain_30d_mm"],
                    "soil_moisture": weather_data["soil_moisture"],
                    "forecast_rain_7d_mm": weather_data["forecast_rain_7d_mm"],
                },
            },
        },
        "forecast_timeline": forecast_timeline,
        "data_sources_status": data_sources_status,
        "recent_earthquakes": recent_eq,
        "active_alerts": [
            {
                "event_id": a["event_id"],
                "hazard_type": a["hazard_type"],
                "title": a["title"],
                "alert_level": a["alert_level"],
                "lat": a["lat"],
                "lon": a["lon"],
                "distance_km": a["distance_km"],
                "url": a["url"],
            }
            for a in nearby_alerts
        ],
        "model_info": {
            "version": str(registry.metrics.get("version", "1.0.0")),
            "trained_on": str(registry.metrics.get("trained_on", "Open hazard datasets")),
            "demo_mode": registry.demo_mode,
            "metrics": registry.metrics.get("hazards") or {},
        },
    }
