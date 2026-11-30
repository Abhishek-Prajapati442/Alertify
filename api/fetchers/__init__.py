"""Concurrent upstream data fetchers for HazardWatch AI / Alertify."""

from .elevation import fetch_elevation_and_slope
from .flood_river import fetch_river_discharge
from .gdacs import fetch_gdacs_alerts
from .geocoding import search_places
from .marine import fetch_marine_sst
from .usgs import fetch_usgs_earthquakes
from .weather import fetch_weather_summary

__all__ = [
    "fetch_elevation_and_slope",
    "fetch_gdacs_alerts",
    "fetch_marine_sst",
    "fetch_river_discharge",
    "fetch_usgs_earthquakes",
    "fetch_weather_summary",
    "search_places",
]
