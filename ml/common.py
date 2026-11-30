"""Shared helpers and sample fallback generators for the HazardWatch ML pipeline."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parent
ROOT_DIR = ML_DIR.parent
SHARED_DIR = ROOT_DIR / "shared"
RAW_DIR = ML_DIR / "data" / "raw"
SAMPLE_DIR = ML_DIR / "data" / "sample"
PROCESSED_DIR = ML_DIR / "data" / "processed"
MODELS_DIR = ML_DIR / "models"
API_MODELS_DIR = ROOT_DIR / "api" / "models"

if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))

# Representative global stations for flood & background weather sampling
GLOBAL_FLOOD_STATIONS = [
    {"name": "Patna_Ganga", "lat": 25.61, "lon": 85.14, "elev": 53.0},
    {"name": "Dhaka_Brahmaputra", "lat": 23.81, "lon": 90.41, "elev": 8.0},
    {"name": "Guwahati_Assam", "lat": 26.14, "lon": 91.74, "elev": 55.0},
    {"name": "Ranchi_Jharkhand", "lat": 23.34, "lon": 85.31, "elev": 651.0},
    {"name": "Kathmandu_Nepal", "lat": 27.71, "lon": 85.32, "elev": 1350.0},
    {"name": "Bangkok_ChaoPhraya", "lat": 13.75, "lon": 100.50, "elev": 2.0},
    {"name": "Jakarta_Ciliwung", "lat": -6.21, "lon": 106.85, "elev": 8.0},
    {"name": "Manila_Pasig", "lat": 14.60, "lon": 120.98, "elev": 5.0},
    {"name": "Houston_BuffaloBayou", "lat": 29.76, "lon": -95.37, "elev": 15.0},
    {"name": "Miami_Coast", "lat": 25.76, "lon": -80.19, "elev": 2.0},
    {"name": "Tokyo_Arakawa", "lat": 35.68, "lon": 139.69, "elev": 40.0},
    {"name": "Manaus_Amazon", "lat": -3.12, "lon": -60.02, "elev": 92.0},
    {"name": "London_Thames", "lat": 51.51, "lon": -0.13, "elev": 11.0},
    {"name": "Cairo_Nile", "lat": 30.04, "lon": 31.24, "elev": 23.0},
    {"name": "Nairobi_Highland", "lat": -1.29, "lon": 36.82, "elev": 1795.0},
    {"name": "Sydney_Hawkesbury", "lat": -33.87, "lon": 151.21, "elev": 19.0},
]


def ensure_dirs() -> None:
    for d in (RAW_DIR, SAMPLE_DIR, PROCESSED_DIR, MODELS_DIR, API_MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def generate_sample_earthquakes(seed: int = 42, n_events: int = 4500) -> pd.DataFrame:
    """Fallback realistic synthetic seismic catalog if USGS download fails."""
    rng = np.random.default_rng(seed)
    hotspots = [
        (35.7, 139.7, 0.25),   # Tokyo / Japan Trench
        (38.0, 142.0, 0.20),   # Tohoku
        (-6.2, 106.8, 0.15),   # Indonesia
        (27.7, 85.3, 0.12),    # Nepal Himalaya
        (14.6, 121.0, 0.10),   # Philippines
        (34.0, -118.2, 0.08),  # California
        (23.3, 85.3, 0.03),    # Jharkhand (low seismicity)
        (25.8, -80.2, 0.01),   # Miami (stable)
        (51.5, -0.1, 0.01),    # London (stable)
        (-33.9, 151.2, 0.05),  # Tasman
    ]
    probs = np.array([h[2] for h in hotspots])
    probs /= probs.sum()
    idx = rng.choice(len(hotspots), size=n_events, p=probs)
    lats = np.array([hotspots[i][0] for i in idx]) + rng.normal(0, 1.2, size=n_events)
    lons = np.array([hotspots[i][1] for i in idx]) + rng.normal(0, 1.2, size=n_events)
    # Gutenberg-Richter exponential magnitudes from M2.5
    mags = np.clip(2.5 + rng.exponential(scale=0.62, size=n_events), 2.5, 7.6)
    depths = np.clip(rng.gamma(shape=2.0, scale=18.0, size=n_events), 2.0, 300.0)
    start = pd.Timestamp("2022-01-01", tz="UTC")
    offsets = rng.uniform(0, 365 * 3.5, size=n_events)
    times = [start + pd.Timedelta(days=float(d)) for d in sorted(offsets)]
    return pd.DataFrame(
        {
            "time": [t.isoformat() for t in times],
            "latitude": np.round(np.clip(lats, -85, 85), 4),
            "longitude": np.round(((lons + 180) % 360) - 180, 4),
            "depth": np.round(depths, 2),
            "mag": np.round(mags, 2),
            "place": "Sample catalog",
        }
    )


def generate_sample_cyclones(seed: int = 42, n_points: int = 3500) -> pd.DataFrame:
    """Fallback realistic IBTrACS-like tropical cyclone track dataset."""
    rng = np.random.default_rng(seed)
    basins = [
        ("NA", 22.0, -72.0, [8, 9, 10]),
        ("EP", 16.0, -112.0, [7, 8, 9, 10]),
        ("WP", 19.0, 130.0, [7, 8, 9, 10, 11]),
        ("NI", 16.5, 86.5, [5, 10, 11, 12]),
        ("SI", -17.0, 62.0, [1, 2, 3]),
        ("SP", -18.0, 168.0, [1, 2, 3]),
    ]
    rows = []
    start_year = 2021
    for i in range(n_points // 10):
        b_name, b_lat, b_lon, peak_months = basins[i % len(basins)]
        year = start_year + (i % 4)
        month = int(rng.choice(peak_months))
        day = int(rng.integers(1, 26))
        t0 = pd.Timestamp(year=year, month=month, day=day, tz="UTC")
        lat = b_lat + rng.normal(0, 3.0)
        lon = b_lon + rng.normal(0, 6.0)
        sid = f"{year}{i:04d}"
        for step in range(10):
            lat_step = float(np.clip(lat + (0.6 if lat > 0 else -0.6) * step + rng.normal(0, 0.3), -40, 45))
            lon_step = float(lon - 0.8 * step + rng.normal(0, 0.4))
            wind_kt = float(np.clip(35 + 45 * math.sin(math.pi * step / 9.0) + rng.normal(0, 8), 20, 145))
            pres = float(np.clip(1010 - 0.65 * (wind_kt - 25), 910, 1014))
            rows.append(
                {
                    "SID": sid,
                    "ISO_TIME": (t0 + pd.Timedelta(hours=6 * step)).strftime("%Y-%m-%d %H:%M:%S"),
                    "BASIN": b_name,
                    "LAT": round(lat_step, 3),
                    "LON": round(((lon_step + 180) % 360) - 180, 3),
                    "WMO_WIND": round(wind_kt, 1),
                    "WMO_PRES": round(pres, 1),
                }
            )
    return pd.DataFrame(rows)


def generate_sample_landslides(seed: int = 42, n_events: int = 1200) -> pd.DataFrame:
    """Fallback realistic NASA COOLR-like landslide catalog."""
    rng = np.random.default_rng(seed)
    regions = [
        (27.7, 85.3, 1450.0, 22.0),   # Nepal Himalayas
        (30.4, 78.1, 1600.0, 24.0),   # Uttarakhand
        (25.6, 91.9, 1300.0, 18.0),   # Meghalaya
        (35.6, 138.8, 900.0, 20.0),   # Japan mountains
        (16.4, 120.6, 1100.0, 21.0),  # Luzon Cordillera
        (-6.9, 107.6, 850.0, 16.0),   # West Java
        (47.6, -122.3, 350.0, 14.0),  # Pacific NW
        (6.2, -75.6, 1500.0, 19.0),   # Andes Colombia
        (23.3, 85.3, 650.0, 4.5),     # Chota Nagpur plateau
    ]
    rows = []
    start = pd.Timestamp("2020-01-01", tz="UTC")
    for i in range(n_events):
        r_lat, r_lon, base_elev, base_slope = regions[i % len(regions)]
        lat = float(r_lat + rng.normal(0, 0.35))
        lon = float(r_lon + rng.normal(0, 0.35))
        # Bias dates toward monsoon/rainy months
        day_offset = int(rng.integers(0, 1800))
        dt = start + pd.Timedelta(days=day_offset)
        rows.append(
            {
                "event_id": f"SAMPLE_LS_{i:05d}",
                "event_date": dt.strftime("%Y-%m-%d"),
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "elevation_hint": round(max(20.0, base_elev + rng.normal(0, 180)), 1),
                "slope_hint": round(max(2.0, base_slope + rng.normal(0, 4.5)), 2),
                "landslide_trigger": "downpour",
                "country_name": "Sample",
            }
        )
    return pd.DataFrame(rows)


def generate_sample_flood_timeseries(seed: int = 42) -> pd.DataFrame:
    """Fallback multi-station daily flood & weather time series if Open-Meteo fails."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    rows: List[dict] = []
    for st in GLOBAL_FLOOD_STATIONS:
        is_monsoon = st["lat"] > 5 and 65 <= st["lon"] <= 130
        base_q = 450.0 if st["elev"] < 60 else 45.0
        rain_series = np.zeros(len(dates))
        discharge_series = np.zeros(len(dates))
        soil_series = np.zeros(len(dates))
        q = base_q
        for idx, dt in enumerate(dates):
            month = dt.month
            seasonal = 1.0
            if is_monsoon and month in (6, 7, 8, 9):
                seasonal = 4.2
            elif not is_monsoon and month in (8, 9, 10, 11):
                seasonal = 2.1
            rain = float(rng.gamma(shape=0.45 * seasonal, scale=9.0 * seasonal))
            if rng.random() < (0.015 * seasonal):
                rain += float(rng.uniform(55.0, 140.0))
            q = 0.86 * q + 0.14 * (base_q * seasonal + rain * (12.0 if st["elev"] < 60 else 1.8))
            soil = float(np.clip(0.22 + 0.0028 * rain + 0.06 * (seasonal - 1.0), 0.10, 0.55))
            rain_series[idx] = rain
            discharge_series[idx] = q
            soil_series[idx] = soil

        for idx, dt in enumerate(dates):
            rows.append(
                {
                    "station": st["name"],
                    "date": dt.strftime("%Y-%m-%d"),
                    "lat": st["lat"],
                    "lon": st["lon"],
                    "elevation_m": st["elev"],
                    "rain_mm": round(rain_series[idx], 2),
                    "discharge_m3s": round(discharge_series[idx], 2),
                    "soil_moisture": round(soil_series[idx], 4),
                    "gdacs_flood": 0,
                }
            )
    return pd.DataFrame(rows)
