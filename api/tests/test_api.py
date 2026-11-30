"""FastAPI endpoint tests (/health, /geocode, /predict, /model-info) + graceful degradation."""

from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from main import create_app


def _mock_all_upstreams(fail_source: str | None = None):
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
                    }
                ]
            },
        )
    )

    if fail_source == "usgs":
        respx.get("https://earthquake.usgs.gov/fdsnws/event/1/query").mock(
            side_effect=httpx.ConnectTimeout("USGS down")
        )
    else:
        respx.get("https://earthquake.usgs.gov/fdsnws/event/1/query").mock(
            return_value=httpx.Response(
                200,
                json={
                    "features": [
                        {
                            "id": "eq1",
                            "properties": {"mag": 3.4, "time": 1_750_000_000_000, "place": "Near Ranchi"},
                            "geometry": {"coordinates": [85.32, 23.35, 12.0]},
                        }
                    ]
                },
            )
        )

    if fail_source == "weather":
        respx.get("https://api.open-meteo.com/v1/forecast").mock(
            return_value=httpx.Response(503)
        )
    else:
        respx.get("https://api.open-meteo.com/v1/forecast").mock(
            return_value=httpx.Response(
                200,
                json={
                    "daily": {
                        "time": [f"2026-11-{d:02d}" for d in range(1, 31)]
                        + [f"2026-12-{d:02d}" for d in range(1, 8)],
                        "precipitation_sum": [3.0] * 30 + [12.0, 24.0, 18.0, 4.0, 0.0, 2.0, 1.0],
                        "wind_speed_10m_max": [14.0] * 37,
                    },
                    "hourly": {
                        "time": ["2026-11-30T12:00"],
                        "soil_moisture_0_to_7cm": [0.36],
                        "pressure_msl": [1008.0],
                        "wind_speed_10m": [14.0],
                    },
                    "current": {"wind_speed_10m": 15.0, "pressure_msl": 1008.0},
                },
            )
        )

    if fail_source == "flood":
        respx.get("https://flood-api.open-meteo.com/v1/flood").mock(
            side_effect=httpx.ReadTimeout("GloFAS timeout")
        )
    else:
        respx.get("https://flood-api.open-meteo.com/v1/flood").mock(
            return_value=httpx.Response(
                200,
                json={
                    "daily": {
                        "time": [f"2026-11-{d:02d}" for d in range(1, 21)] + ["2026-12-01"],
                        "river_discharge": [25.0] * 20 + [65.0],
                    }
                },
            )
        )

    respx.get("https://api.open-meteo.com/v1/elevation").mock(
        return_value=httpx.Response(200, json={"elevation": [651.0, 665.0, 640.0, 658.0, 648.0]})
    )
    respx.get("https://marine-api.open-meteo.com/v1/marine").mock(
        return_value=httpx.Response(200, json={"hourly": {"sea_surface_temperature": [28.0]}})
    )
    respx.get("https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH").mock(
        return_value=httpx.Response(200, json={"features": []})
    )


def test_health_and_model_info():
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] in ("ok", "degraded")
        assert len(body["models_loaded"]) == 4

        mi = client.get("/model-info")
        assert mi.status_code == 200
        assert "hazards" in mi.json()


@respx.mock
def test_geocode_and_predict_ranchi():
    _mock_all_upstreams()
    app = create_app()
    with TestClient(app) as client:
        g = client.get("/geocode", params={"q": "Ranchi"})
        assert g.status_code == 200
        assert g.json()["results"][0]["name"] == "Ranchi"

        p = client.get("/predict", params={"place": "Ranchi"})
        assert p.status_code == 200
        data = p.json()
        assert data["location"]["name"] == "Ranchi"
        assert set(data["hazards"].keys()) == {"earthquake", "flood", "cyclone", "landslide"}
        assert len(data["forecast_timeline"]) == 7
        assert all(v == "ok" for v in data["data_sources_status"].values())
        for hz in data["hazards"].values():
            assert 0.0 <= hz["risk_percent"] <= 100.0
            assert len(hz["top_factors"]) >= 1


@respx.mock
def test_predict_graceful_degradation_when_upstream_fails():
    _mock_all_upstreams(fail_source="flood")
    app = create_app()
    with TestClient(app) as client:
        p = client.get("/predict", params={"lat": 27.71, "lon": 85.32, "name": "Kathmandu"})
        assert p.status_code == 200
        data = p.json()
        assert data["data_sources_status"]["open_meteo_flood"] == "failed"
        assert "unavailable" in data["hazards"]["flood"]["confidence_note"].lower()
        # Kathmandu is >500 km from coast -> cyclone must be Very Low
        assert data["hazards"]["cyclone"]["risk_level"] == "Very Low"
        assert data["hazards"]["earthquake"]["risk_percent"] >= 0.0


@pytest.mark.integration
def test_live_predict_integration():
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/predict", params={"place": "Ranchi"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["location"]["name"] == "Ranchi"
        assert set(data["hazards"].keys()) == {"earthquake", "flood", "cyclone", "landslide"}
