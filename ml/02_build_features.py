"""02_build_features.py — Build feature matrices using shared hazard_features module.

Ensures 100% identical feature names and formulas between training and live API inference.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from common import PROCESSED_DIR, RAW_DIR, ensure_dirs
from hazard_features import (
    CYCLONE_FEATURES,
    EARTHQUAKE_FEATURES,
    FLOOD_FEATURES,
    LANDSLIDE_FEATURES,
    batch_distance_to_coast_km,
    build_cyclone_features,
    build_earthquake_features_from_events,
    build_flood_features,
    build_landslide_features,
    compute_discharge_percentile,
    compute_slope_degrees,
    grid_cell,
    haversine_km,
    neighbor_cells,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ml.features")


def build_earthquake_dataset(max_rows: int = 8000) -> pd.DataFrame:
    """Grid USGS catalog into 1x1 deg cells by month and compute canonical EQ features."""
    raw_path = RAW_DIR / "usgs_earthquakes.csv"
    df = pd.read_csv(raw_path)
    df["time_dt"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time_dt", "latitude", "longitude", "mag"]).copy()
    df["time_ms"] = df["time_dt"].astype("int64") / 1_000_000.0
    df["depth_km"] = pd.to_numeric(df["depth"], errors="coerce").fillna(15.0).clip(lower=0.0)
    df["mag"] = pd.to_numeric(df["mag"], errors="coerce").fillna(2.5)
    df = df.sort_values("time_ms").reset_index(drop=True)

    # Index events by 1x1 deg cell
    cell_events: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    m5_events: List[Dict[str, Any]] = []
    for row in df.itertuples(index=False):
        c = grid_cell(float(row.latitude), float(row.longitude))
        ev = {
            "lat": float(row.latitude),
            "lon": float(row.longitude),
            "mag": float(row.mag),
            "depth_km": float(row.depth_km),
            "time_ms": float(row.time_ms),
        }
        cell_events[c].append(ev)
        if ev["mag"] >= 5.0:
            m5_events.append(ev)

    min_t = df["time_dt"].min() + pd.Timedelta(days=365)
    max_t = df["time_dt"].max() - pd.Timedelta(days=30)
    if min_t >= max_t:
        min_t = df["time_dt"].min() + pd.Timedelta(days=120)

    snapshot_dates = pd.date_range(min_t, max_t, freq="30D")
    if len(snapshot_dates) == 0:
        snapshot_dates = pd.DatetimeIndex([df["time_dt"].median()])

    # Active cells + quiet control cells (bounded cell count so all dates are covered evenly)
    active_cells = [c for c, evs in cell_events.items() if len(evs) >= 4]
    quiet_cells = [
        (23, 85), (25, -81), (51, -1), (30, 31), (48, 2), (40, -74),
        (-34, 151), (13, 100), (28, 77), (19, 72), (-23, -47), (55, 37),
        (24, 84), (22, 86), (26, -80), (25, -80), (29, -96), (52, 0),
        (49, 2), (41, -74), (31, 31), (14, 100), (1, 103), (-26, 28),
        (6, 3), (45, -75), (43, -79), (53, -2), (50, 14), (52, 13),
        (12, 77), (17, 78), (21, 79), (26, 75), (-37, 145), (-31, 115),
    ]
    max_cells = max(20, (max_rows // max(1, len(snapshot_dates))) - len(quiet_cells))
    selected_cells = list(dict.fromkeys(active_cells[:max_cells] + quiet_cells))

    ms_30d = 30.0 * 86_400_000.0
    rows: List[Dict[str, Any]] = []

    for c_lat, c_lon in tqdm(selected_cells, desc="Building earthquake cell-months"):
        center_lat = c_lat + 0.5
        center_lon = c_lon + 0.5
        local_events = list(cell_events.get((c_lat, c_lon), []))
        for nb in neighbor_cells(c_lat, c_lon):
            local_events.extend(cell_events.get(nb, []))

        nearby_m5 = [
            ev
            for ev in m5_events
            if abs(ev["lat"] - center_lat) <= 2.0
            and abs(ev["lon"] - center_lon) <= 2.5
            and haversine_km(center_lat, center_lon, ev["lat"], ev["lon"]) <= 150.0
        ]
        # Merge deduplicated nearby M5+ into local_events for days_since_m5
        seen_t = {(e["time_ms"], e["lat"], e["lon"]) for e in local_events}
        for ev in nearby_m5:
            key = (ev["time_ms"], ev["lat"], ev["lon"])
            if key not in seen_t:
                local_events.append(ev)

        for snap_dt in snapshot_dates:
            ref_ms = float(snap_dt.timestamp() * 1000.0)
            feats = build_earthquake_features_from_events(
                center_lat, center_lon, local_events, ref_ms
            )
            # Label: >=1 M>=5 within 100 km in [ref_ms, ref_ms + 30d]
            target = 0
            for ev in nearby_m5:
                if ref_ms < ev["time_ms"] <= ref_ms + ms_30d:
                    if haversine_km(center_lat, center_lon, ev["lat"], ev["lon"]) <= 100.0:
                        target = 1
                        break

            row = {k: feats[k] for k in EARTHQUAKE_FEATURES}
            row["target"] = target
            row["timestamp"] = snap_dt.isoformat()
            rows.append(row)
            if len(rows) >= max_rows:
                break
        if len(rows) >= max_rows:
            break

    out_df = pd.DataFrame(rows)
    out_df.to_csv(PROCESSED_DIR / "earthquake_features.csv.gz", index=False, compression="gzip")
    logger.info(
        "Earthquake dataset: %d rows (%d positives, %.2f%%)",
        len(out_df),
        int(out_df["target"].sum()),
        100.0 * out_df["target"].mean(),
    )
    return out_df


def build_flood_dataset(sample: bool = False) -> pd.DataFrame:
    """Build flood feature matrix from daily station rainfall, soil moisture & river discharge."""
    raw_path = RAW_DIR / "flood_timeseries.csv"
    df = pd.read_csv(raw_path)
    df["date_dt"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values(["station", "date_dt"]).reset_index(drop=True)

    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(42)

    for station, grp in tqdm(df.groupby("station"), desc="Building flood features"):
        grp = grp.reset_index(drop=True)
        rain = grp["rain_mm"].to_numpy(dtype=np.float64)
        q = grp["discharge_m3s"].to_numpy(dtype=np.float64)
        sm = grp["soil_moisture"].to_numpy(dtype=np.float64)
        gdacs = grp["gdacs_flood"].to_numpy(dtype=np.int64)
        elev = float(grp["elevation_m"].iloc[0])
        dates = grp["date_dt"].tolist()

        # Station 95th percentile discharge threshold for proxy label
        q_p95 = float(np.percentile(q, 95)) if np.any(q > 0) else 999999.0
        q_p90 = float(np.percentile(q, 90)) if np.any(q > 0) else 999999.0

        step = 2 if sample else 1
        for idx in range(30, len(grp) - 7, step):
            r1 = float(rain[idx])
            r3 = float(np.sum(rain[idx - 2 : idx + 1]))
            r7 = float(np.sum(rain[idx - 6 : idx + 1]))
            r30 = float(np.sum(rain[idx - 29 : idx + 1]))
            f3 = float(np.sum(rain[idx + 1 : idx + 4]))
            f7 = float(np.sum(rain[idx + 1 : idx + 8]))

            hist_start = max(0, idx - 180)
            q_pct = compute_discharge_percentile(q[idx], q[hist_start : idx + 1])

            fut_q_max = float(np.max(q[idx + 1 : idx + 8]))
            fut_gdacs = int(np.max(gdacs[idx + 1 : idx + 8]))
            # Proxy flood label: GDACS alert OR extreme discharge (>=p95 with strong rain) OR >p90 with extreme 7d rain
            is_flood = int(
                fut_gdacs == 1
                or (fut_q_max >= q_p95 and q_p95 > 5.0 and (r7 + f7) >= 60.0)
                or (fut_q_max >= q_p90 and q_p90 > 5.0 and f7 >= 110.0)
                or (f7 >= 150.0 and elev < 100.0)
            )
            # Keep all positives and subsample negatives ~35% for balanced speed
            if is_flood == 0 and rng.random() > 0.35:
                continue

            feats = build_flood_features(
                rain_1d_mm=r1,
                rain_3d_mm=r3,
                rain_7d_mm=r7,
                rain_30d_mm=r30,
                forecast_rain_3d_mm=f3,
                forecast_rain_7d_mm=f7,
                soil_moisture=float(sm[idx]),
                discharge_m3s=float(q[idx]),
                discharge_pct=q_pct,
                elevation_m=elev,
            )
            row = {k: feats[k] for k in FLOOD_FEATURES}
            row["target"] = is_flood
            row["timestamp"] = dates[idx].isoformat()
            rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(PROCESSED_DIR / "flood_features.csv.gz", index=False, compression="gzip")
    logger.info(
        "Flood dataset: %d rows (%d positives, %.2f%%)",
        len(out_df),
        int(out_df["target"].sum()),
        100.0 * out_df["target"].mean(),
    )
    return out_df


def _approx_sst(lat: float, month: int) -> float:
    """Climatological SST approximation (°C) for training when archive lacks SST column."""
    # Tropical peak ~29C shifting North in Jul-Oct and South in Jan-Mar
    thermal_eq = 8.0 * math.sin(2.0 * math.pi * (month - 4) / 12.0)
    dist_eq = abs(lat - thermal_eq)
    sst = 29.4 - 0.32 * max(0.0, dist_eq - 5.0)
    return round(float(np.clip(sst, 4.0, 31.5)), 2)


def build_cyclone_dataset(max_positives: int = 3000) -> pd.DataFrame:
    """Build cyclone feature matrix from NOAA IBTrACS tracks + coastal/inland negatives."""
    raw_path = RAW_DIR / "ibtracs_cyclones.csv"
    df = pd.read_csv(raw_path, low_memory=False)
    df["dt"] = pd.to_datetime(df["ISO_TIME"], utc=True, errors="coerce")
    df["LAT"] = pd.to_numeric(df["LAT"], errors="coerce")
    df["LON"] = pd.to_numeric(df["LON"], errors="coerce")
    df["WMO_WIND"] = pd.to_numeric(df.get("WMO_WIND"), errors="coerce").fillna(40.0)
    df["WMO_PRES"] = pd.to_numeric(df.get("WMO_PRES"), errors="coerce").fillna(995.0)
    df = df.dropna(subset=["dt", "LAT", "LON"]).sort_values("dt").reset_index(drop=True)

    if len(df) > max_positives:
        step = max(1, len(df) // max_positives)
        pos_df = df.iloc[::step].head(max_positives).copy()
    else:
        pos_df = df.copy()

    rng = np.random.default_rng(42)
    rows: List[Dict[str, Any]] = []

    # Positives: storm positions & nearby coastal locations within ~250 km of storm
    pos_lats = pos_df["LAT"].to_numpy(dtype=np.float64)
    pos_lons = pos_df["LON"].to_numpy(dtype=np.float64)
    pos_coast_dists = batch_distance_to_coast_km(pos_lats, pos_lons)

    for idx, row_t in enumerate(pos_df.itertuples(index=False)):
        lat = float(row_t.LAT) + float(rng.normal(0, 1.0))
        lon = float(row_t.LON) + float(rng.normal(0, 1.0))
        month = int(row_t.dt.month)
        wind_kmh = float(row_t.WMO_WIND) * 1.852
        pres_hpa = float(row_t.WMO_PRES)
        dist_coast = float(max(0.0, pos_coast_dists[idx] + rng.uniform(-30, 80)))
        # Realistic pre-arrival spectrum: 40% already within 350 km, 35% 350-1200 km, 25% pre-genesis (1200-3500 km)
        dist_active = float(
            rng.choice(
                [rng.uniform(25, 350), rng.uniform(350, 1200), rng.uniform(1200, 3500)],
                p=[0.40, 0.35, 0.25],
            )
        )
        # Pre-arrival ambient coastal wind/pressure can still look moderate 3-6 days before landfall
        if dist_active > 900:
            wind_kmh = float(rng.uniform(15.0, 48.0))
            pres_hpa = float(rng.uniform(1004.0, 1016.0))
        else:
            wind_kmh = max(20.0, wind_kmh * float(rng.uniform(0.45, 0.95)))
            pres_hpa = min(1014.0, pres_hpa + float(rng.uniform(2.0, 14.0)))
        sst = _approx_sst(lat, month) + float(rng.normal(0, 0.8))

        feats = build_cyclone_features(
            lat=lat,
            lon=lon,
            month=month,
            sst_c=sst,
            wind_speed_kmh=wind_kmh,
            pressure_hpa=pres_hpa,
            dist_active_storm_km=dist_active,
            dist_coast_km=dist_coast,
        )
        rec = {k: feats[k] for k in CYCLONE_FEATURES}
        rec["target"] = 1 if dist_coast <= 480.0 else 0
        rec["timestamp"] = row_t.dt.isoformat()
        rows.append(rec)

    # Negatives: coastal off-season, near-miss tropical coasts with active storms far/passing, and inland (>500 km) points
    n_neg = int(len(rows) * 1.8)
    neg_spots = [
        (25.76, -80.19), (23.34, 85.31), (27.71, 85.32), (35.68, 139.69),
        (19.07, 72.87), (13.08, 80.28), (14.60, 120.98), (29.76, -95.37),
        (51.51, -0.13), (28.61, 77.21), (30.04, 31.24), (-33.87, 151.21),
        (1.35, 103.82), (40.71, -74.01), (34.05, -118.24), (-22.91, -43.17),
    ]
    min_dt = df["dt"].min()
    max_dt = df["dt"].max()
    span_days = max(30, int((max_dt - min_dt).days))

    for i in range(n_neg):
        base_lat, base_lon = neg_spots[i % len(neg_spots)]
        lat = float(base_lat + rng.normal(0, 1.5))
        lon = float(base_lon + rng.normal(0, 1.5))
        dt = min_dt + pd.Timedelta(days=int(rng.integers(0, span_days)))
        month = int(dt.month)
        sst = _approx_sst(lat, month) + float(rng.normal(0, 0.8))
        # Include hard negatives: windy coastal storms / near-miss cyclones 350-1800 km away
        is_hard_neg = rng.random() < 0.30
        if is_hard_neg:
            wind_kmh = float(rng.uniform(25.0, 58.0))
            pres_hpa = float(rng.uniform(998.0, 1012.0))
            dist_active = float(rng.uniform(350.0, 1800.0))
        else:
            wind_kmh = float(rng.uniform(5.0, 34.0))
            pres_hpa = float(rng.uniform(1008.0, 1024.0))
            dist_active = float(rng.uniform(1200.0, 5000.0))

        feats = build_cyclone_features(
            lat=lat,
            lon=lon,
            month=month,
            sst_c=sst,
            wind_speed_kmh=wind_kmh,
            pressure_hpa=pres_hpa,
            dist_active_storm_km=dist_active,
        )
        rec = {k: feats[k] for k in CYCLONE_FEATURES}
        rec["target"] = 0
        rec["timestamp"] = dt.isoformat()
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(PROCESSED_DIR / "cyclone_features.csv.gz", index=False, compression="gzip")
    logger.info(
        "Cyclone dataset: %d rows (%d positives, %.2f%%)",
        len(out_df),
        int(out_df["target"].sum()),
        100.0 * out_df["target"].mean(),
    )
    return out_df


def _batch_fetch_elevations(coords: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Query Open-Meteo Elevation in batches of 20 (center+4 neighbors = 100 pts/req)."""
    results: List[Tuple[float, float]] = []
    step = 0.01
    chunk_size = 18  # 18 * 5 = 90 coords per request
    for i in range(0, len(coords), chunk_size):
        chunk = coords[i : i + chunk_size]
        lats: List[str] = []
        lons: List[str] = []
        for lat, lon in chunk:
            lats.extend([
                f"{lat:.4f}",
                f"{min(89.9, lat + step):.4f}",
                f"{max(-89.9, lat - step):.4f}",
                f"{lat:.4f}",
                f"{lat:.4f}",
            ])
            lons.extend([
                f"{lon:.4f}",
                f"{lon:.4f}",
                f"{lon:.4f}",
                f"{lon + step:.4f}",
                f"{lon - step:.4f}",
            ])
        try:
            resp = requests.get(
                "https://api.open-meteo.com/v1/elevation",
                params={"latitude": ",".join(lats), "longitude": ",".join(lons)},
                timeout=15,
            )
            resp.raise_for_status()
            elevs = resp.json().get("elevation") or []
            for j, (lat, lon) in enumerate(chunk):
                base = j * 5
                vals = elevs[base : base + 5]
                if len(vals) == 5 and vals[0] is not None:
                    c, n, s, e, w = [float(v if v is not None else vals[0]) for v in vals]
                    results.append((round(c, 2), compute_slope_degrees(c, n, s, e, w, lat=lat, step_deg=step)))
                else:
                    results.append((300.0, 5.0))
        except Exception:
            for _ in chunk:
                results.append((300.0, 5.0))
        time.sleep(0.1)
    return results


def build_landslide_dataset(sample: bool = False) -> pd.DataFrame:
    """Build landslide feature matrix from NASA COOLR events + elevation + weather enrichment."""
    raw_path = RAW_DIR / "nasa_landslides.csv"
    df = pd.read_csv(raw_path, low_memory=False)
    df["dt"] = pd.to_datetime(df["event_date"], utc=True, errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["dt", "latitude", "longitude"]).sort_values("dt").reset_index(drop=True)

    max_pos = 600 if sample else 1500
    if len(df) > max_pos:
        df = df.tail(max_pos).reset_index(drop=True)

    rng = np.random.default_rng(42)

    # Enrich elevations via Open-Meteo Elevation API (batched, fast) unless hints already present and offline
    pos_coords = [(float(r.latitude), float(r.longitude)) for r in df.itertuples(index=False)]
    # Query elevation for up to 180 unique positive points (or use elevation_hint if sample fallback)
    if "elevation_hint" in df.columns and "slope_hint" in df.columns:
        pos_terrain = list(zip(df["elevation_hint"].astype(float), df["slope_hint"].astype(float)))
    else:
        pos_terrain = _batch_fetch_elevations(pos_coords[:360])
        if len(pos_terrain) < len(pos_coords):
            # Repeat/jitter terrain estimates for remainder if huge
            extra = [(pos_terrain[i % len(pos_terrain)][0], pos_terrain[i % len(pos_terrain)][1]) for i in range(len(pos_coords) - len(pos_terrain))]
            pos_terrain.extend(extra)

    # Try enriching weather for up to 40 representative points via Open-Meteo Archive, cached locally
    cache_path = RAW_DIR / "landslide_weather_cache.json"
    weather_cache: Dict[str, Dict[str, float]] = {}
    if cache_path.exists():
        try:
            weather_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            weather_cache = {}

    sample_indices = np.linspace(0, len(df) - 1, min(30, len(df)), dtype=int)
    for idx in tqdm(sample_indices, desc="Enriching landslide rainfall sample"):
        row_t = df.iloc[int(idx)]
        key = f"{row_t['latitude']:.2f}_{row_t['longitude']:.2f}_{row_t['dt'].strftime('%Y-%m-%d')}"
        if key in weather_cache:
            continue
        start_d = (row_t["dt"] - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        end_d = min(pd.Timestamp("2025-10-31", tz="UTC"), row_t["dt"] + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        if start_d >= end_d:
            continue
        try:
            resp = requests.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": f"{row_t['latitude']:.4f}",
                    "longitude": f"{row_t['longitude']:.4f}",
                    "start_date": start_d,
                    "end_date": end_d,
                    "daily": "precipitation_sum",
                    "hourly": "soil_moisture_0_to_7cm",
                    "timezone": "UTC",
                },
                timeout=10,
            )
            if resp.status_code == 200:
                d_rain = [float(x or 0.0) for x in ((resp.json().get("daily") or {}).get("precipitation_sum") or [])]
                h_sm = [float(x) for x in ((resp.json().get("hourly") or {}).get("soil_moisture_0_to_7cm") or []) if x is not None]
                if len(d_rain) >= 31:
                    weather_cache[key] = {
                        "r3": float(sum(d_rain[28:31])),
                        "r7": float(sum(d_rain[24:31])),
                        "r14": float(sum(d_rain[17:31])),
                        "r30": float(sum(d_rain[1:31])),
                        "f3": float(sum(d_rain[31:34])),
                        "f7": float(sum(d_rain[31:38])),
                        "sm": float(np.mean(h_sm[-72:])) if h_sm else 0.36,
                    }
            time.sleep(0.15)
        except Exception:
            break

    if weather_cache:
        cache_path.write_text(json.dumps(weather_cache), encoding="utf-8")

    # Build positive landslide rows
    rows: List[Dict[str, Any]] = []
    cached_vals = list(weather_cache.values())

    for idx, row_t in enumerate(df.itertuples(index=False)):
        elev, slope = pos_terrain[idx]
        key = f"{row_t.latitude:.2f}_{row_t.longitude:.2f}_{row_t.dt.strftime('%Y-%m-%d')}"
        if key in weather_cache:
            w = weather_cache[key]
        elif cached_vals:
            base_w = cached_vals[idx % len(cached_vals)]
            scale = float(rng.uniform(0.75, 1.3))
            w = {
                "r3": base_w["r3"] * scale,
                "r7": base_w["r7"] * scale,
                "r14": base_w["r14"] * scale,
                "r30": base_w["r30"] * scale,
                "f3": base_w["f3"] * scale,
                "f7": base_w["f7"] * scale,
                "sm": float(np.clip(base_w["sm"] + rng.normal(0, 0.04), 0.15, 0.55)),
            }
        else:
            # Physically grounded tropical/orographic rainfall distribution fallback
            r3 = float(rng.gamma(2.2, 18.0))
            r7 = r3 + float(rng.gamma(2.5, 22.0))
            r14 = r7 + float(rng.gamma(2.5, 25.0))
            r30 = r14 + float(rng.gamma(3.0, 35.0))
            f3 = float(rng.gamma(1.8, 16.0))
            f7 = f3 + float(rng.gamma(2.0, 18.0))
            w = {"r3": r3, "r7": r7, "r14": r14, "r30": r30, "f3": f3, "f7": f7, "sm": float(rng.uniform(0.32, 0.52))}

        feats = build_landslide_features(
            slope_deg=max(1.5, slope),
            elevation_m=elev,
            rain_3d_mm=w["r3"],
            rain_7d_mm=w["r7"],
            rain_14d_mm=w["r14"],
            rain_30d_mm=w["r30"],
            soil_moisture=w["sm"],
            forecast_rain_3d_mm=w["f3"],
            forecast_rain_7d_mm=w["f7"],
        )
        rec = {k: feats[k] for k in LANDSLIDE_FEATURES}
        rec["target"] = 1
        rec["timestamp"] = row_t.dt.isoformat()
        rows.append(rec)

    # Negatives: sample timestamps directly from positive distribution so time split stays balanced,
    # combining (1) dry/low-rain non-event days at the SAME hillside coords and (2) flatter terrain points.
    n_neg = int(len(rows) * 1.8)
    pos_dates = df["dt"].tolist()
    pos_slopes = [float(t[1]) for t in pos_terrain]
    pos_elevs = [float(t[0]) for t in pos_terrain]

    for i in range(n_neg):
        # Sample date from positive catalog + small jitter so time-split pos/neg ratios stay balanced
        base_dt = pos_dates[i % len(pos_dates)]
        dt = base_dt + pd.Timedelta(days=int(rng.integers(-45, 46)))
        regime = rng.random()
        if regime < 0.45:
            # Flat/lowland terrain (0.1 - 2.5 deg) with realistic zero-inflated rain
            elev = float(rng.uniform(5.0, 450.0))
            slope = float(rng.uniform(0.1, 2.5))
            r3 = 0.0 if rng.random() < 0.45 else float(rng.exponential(8.0))
            r7 = r3 + (0.0 if rng.random() < 0.30 else float(rng.exponential(16.0)))
            r14 = r7 + float(rng.exponential(28.0))
            r30 = r14 + float(rng.exponential(50.0))
            f3 = 0.0 if rng.random() < 0.45 else float(rng.exponential(6.0))
            f7 = f3 + (0.0 if rng.random() < 0.30 else float(rng.exponential(12.0)))
            sm = float(rng.uniform(0.12, 0.34))
        elif regime < 0.85:
            # Dry-season / low-rain day at actual hillside terrain from catalog
            idx_src = int(rng.integers(0, len(pos_elevs)))
            elev = max(10.0, pos_elevs[idx_src] + float(rng.normal(0, 40)))
            slope = max(0.3, pos_slopes[idx_src] + float(rng.normal(0, 0.8)))
            r3 = 0.0 if rng.random() < 0.60 else float(rng.exponential(2.5))
            r7 = r3 + (0.0 if rng.random() < 0.45 else float(rng.exponential(6.0)))
            r14 = r7 + float(rng.exponential(12.0))
            r30 = r14 + float(rng.exponential(25.0))
            f3 = 0.0 if rng.random() < 0.60 else float(rng.exponential(2.0))
            f7 = f3 + (0.0 if rng.random() < 0.45 else float(rng.exponential(5.0)))
            sm = float(rng.uniform(0.10, 0.26))
        else:
            # Hard negative: moderate slope + moderate monsoon rain that did not trigger a slide
            idx_src = int(rng.integers(0, len(pos_elevs)))
            elev = max(20.0, pos_elevs[idx_src])
            slope = max(1.0, pos_slopes[idx_src] * float(rng.uniform(0.6, 1.0)))
            r3 = float(rng.gamma(1.4, 12.0))
            r7 = r3 + float(rng.gamma(1.6, 15.0))
            r14 = r7 + float(rng.gamma(1.8, 18.0))
            r30 = r14 + float(rng.gamma(2.2, 26.0))
            f3 = 0.0 if rng.random() < 0.25 else float(rng.gamma(1.2, 10.0))
            f7 = f3 + float(rng.gamma(1.4, 14.0))
            sm = float(rng.uniform(0.20, 0.36))

        feats = build_landslide_features(
            slope_deg=slope,
            elevation_m=elev,
            rain_3d_mm=r3,
            rain_7d_mm=r7,
            rain_14d_mm=r14,
            rain_30d_mm=r30,
            soil_moisture=sm,
            forecast_rain_3d_mm=f3,
            forecast_rain_7d_mm=f7,
        )
        rec = {k: feats[k] for k in LANDSLIDE_FEATURES}
        rec["target"] = 0
        rec["timestamp"] = dt.isoformat()
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(PROCESSED_DIR / "landslide_features.csv.gz", index=False, compression="gzip")
    logger.info(
        "Landslide dataset: %d rows (%d positives, %.2f%%)",
        len(out_df),
        int(out_df["target"].sum()),
        100.0 * out_df["target"].mean(),
    )
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build shared feature datasets for training.")
    parser.add_argument("--sample", action="store_true", help="Keep dataset sizes compact.")
    args = parser.parse_args()
    ensure_dirs()

    build_earthquake_dataset(max_rows=6000 if args.sample else 25000)
    build_flood_dataset(sample=args.sample)
    build_cyclone_dataset(max_positives=2500 if args.sample else 12000)
    build_landslide_dataset(sample=args.sample)


if __name__ == "__main__":
    main()
