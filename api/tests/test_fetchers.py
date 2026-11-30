"""Mocked unit tests for all async upstream data fetchers + graceful degradation."""

from __future__ import annotations

import httpx
import pytest
import respx

from fetchers import (
    fetch_elevation_and_slope,
    fetch_gdacs_alerts,
    fetch_marine_sst,
    fetch_river_discharge,
    fetch_usgs_earthquakes,
    fetch_weather_summary,
    search_places,
)


@pytest.mark.asyncio
@respx.mock
async def test_geocode_success_and_failure():
    respx.get("https://geocoding-api.open-meteo.com/v1/search").mock(
        return_value=httpx.Response(
            200,
            json={
                "results": [
                    {
                        "name": "Ranchi",
                        "country": "India",
                        "latitude": 23.3441,
                        "longitude": 85.3096,
                        "admin1": "Jharkhand",
                        "population": 1126741,
                    }
                ]
            },
        )
    )
    async with httpx.AsyncClient() as client:
        results, status = await search_places(client, "Ranchi")
    assert status == "ok"
    assert len(results) == 1
    assert results[0]["name"] == "Ranchi"
    assert results[0]["lat"] == pytest.approx(23.3441)

    respx.get("https://geocoding-api.open-meteo.com/v1/search").mock(
        return_value=httpx.Response(503)
    )
    async with httpx.AsyncClient() as client:
        results_fail, status_fail = await search_places(client, "Ranchi", max_retries=0)
    assert status_fail == "failed"
    assert results_fail == []


@pytest.mark.asyncio
@respx.mock
async def test_usgs_fetch_and_degradation():
    now_ms = 1_750_000_000_000
    respx.get("https://earthquake.usgs.gov/fdsnws/event/1/query").mock(
        return_value=httpx.Response(
            200,
            json={
                "features": [
                    {
                        "id": "us1000test",
                        "properties": {"mag": 4.6, "time": now_ms, "place": "Near Ranchi"},
                        "geometry": {"coordinates": [85.35, 23.35, 18.0]},
                    }
                ]
            },
        )
    )
    async with httpx.AsyncClient() as client:
        data, status = await fetch_usgs_earthquakes(client, 23.3441, 85.3096, max_retries=0)
    assert status == "ok"
    assert len(data["events"]) >= 1
    assert data["max_mag_365d"] == 4.6

    respx.get("https://earthquake.usgs.gov/fdsnws/event/1/query").mock(
        side_effect=httpx.ConnectTimeout("timeout")
    )
    async with httpx.AsyncClient() as client:
        fail_data, fail_status = await fetch_usgs_earthquakes(client, 23.3441, 85.3096, max_retries=0)
    assert fail_status == "failed"
    assert fail_data["events"] == []


@pytest.mark.asyncio
@respx.mock
async def test_weather_elevation_river_marine_gdacs_mocked():
    # Weather
    respx.get("https://api.open-meteo.com/v1/forecast").mock(
        return_value=httpx.Response(
            200,
            json={
                "daily": {
                    "time": [f"2026-11-{d:02d}" for d in range(1, 31)]
                    + [f"2026-12-{d:02d}" for d in range(1, 8)],
                    "precipitation_sum": [2.0] * 30 + [10.0, 15.0, 5.0, 0.0, 0.0, 1.0, 2.0],
                    "wind_speed_10m_max": [12.0] * 37,
                },
                "hourly": {
                    "time": ["2026-11-30T12:00"],
                    "soil_moisture_0_to_7cm": [0.34],
                    "pressure_msl": [1009.5],
                    "wind_speed_10m": [14.0],
                },
                "current": {"wind_speed_10m": 15.0, "pressure_msl": 1009.0},
            },
        )
    )
    # River discharge
    respx.get("https://flood-api.open-meteo.com/v1/flood").mock(
        return_value=httpx.Response(
            200,
            json={
                "daily": {
                    "time": [f"2026-11-{d:02d}" for d in range(1, 21)] + ["2026-12-01"],
                    "river_discharge": [10.0] * 19 + [50.0, 80.0],
                }
            },
        )
    )
    # Elevation
    respx.get("https://api.open-meteo.com/v1/elevation").mock(
        return_value=httpx.Response(200, json={"elevation": [651.0, 670.0, 640.0, 660.0, 645.0]})
    )
    # Marine
    respx.get("https://marine-api.open-meteo.com/v1/marine").mock(
        return_value=httpx.Response(
            200, json={"hourly": {"sea_surface_temperature": [28.4]}}
        )
    )
    # GDACS GeoJSON
    respx.get("https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH").mock(
        return_value=httpx.Response(
            200,
            json={
                "features": [
                    {
                        "properties": {
                            "eventid": "TC101",
                            "eventtype": "TC",
                            "alertlevel": "Orange",
                            "name": "Cyclone Test",
                        },
                        "geometry": {"coordinates": [87.0, 19.5]},
                    }
                ]
            },
        )
    )

    async with httpx.AsyncClient() as client:
        weather, w_status = await fetch_weather_summary(client, 23.34, 85.31, max_retries=0)
        river, r_status = await fetch_river_discharge(client, 23.34, 85.31, max_retries=0)
        elev, e_status = await fetch_elevation_and_slope(client, 23.34, 85.31, max_retries=0)
        marine, m_status = await fetch_marine_sst(client, 23.34, 85.31, max_retries=0)
        gdacs, g_status = await fetch_gdacs_alerts(client, 23.34, 85.31, max_retries=0)

    assert w_status == "ok"
    assert weather["soil_moisture"] == pytest.approx(0.34)
    assert r_status == "ok"
    assert river["discharge_pct"] >= 90.0
    assert e_status == "ok"
    assert elev["elevation_m"] == 651.0
    assert elev["slope_deg"] > 0.0
    assert m_status == "ok"
    assert marine["sst_c"] == pytest.approx(28.4)
    assert g_status == "ok"
    assert len(gdacs["active_alerts"]) == 1
    assert gdacs["dist_active_storm_km"] < 600.0
