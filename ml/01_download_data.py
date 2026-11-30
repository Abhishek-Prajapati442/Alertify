"""01_download_data.py — Download and cache training datasets into ml/data/raw.

Usage:
    python 01_download_data.py --sample   # fast mode (~1-3 minutes)
    python 01_download_data.py            # fuller historical pull
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from io import StringIO
from typing import Any, Dict, List

import pandas as pd
import requests
from tqdm import tqdm

from common import (
    GLOBAL_FLOOD_STATIONS,
    RAW_DIR,
    SAMPLE_DIR,
    ensure_dirs,
    generate_sample_cyclones,
    generate_sample_earthquakes,
    generate_sample_flood_timeseries,
    generate_sample_landslides,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ml.download")


def request_with_retries(
    url: str,
    params: Dict[str, Any] | None = None,
    timeout: int = 25,
    max_retries: int = 3,
    stream: bool = False,
) -> requests.Response:
    last_err: Exception | None = None
    headers = {
        "User-Agent": "HazardWatchAI/1.0 (educational-ml-pipeline)",
        "Connection": "close",
    }
    for attempt in range(max_retries):
        try:
            resp = requests.get(
                url, params=params, headers=headers, timeout=timeout, stream=stream
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {resp.status_code} from {url}")
            resp.raise_for_status()
            return resp
        except requests.HTTPError as exc:
            # Do not retry client 4xx (e.g. 404)
            raise RuntimeError(f"HTTP error fetching {url}: {exc}") from exc
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                sleep_s = 1.2 * (2**attempt)
                logger.warning("Retry %d/%d for %s after error: %s", attempt + 1, max_retries, url, exc)
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def download_earthquakes(sample: bool) -> str:
    """Download USGS FDSN earthquake catalog in time chunks."""
    out_path = RAW_DIR / "usgs_earthquakes.csv"
    if out_path.exists() and out_path.stat().st_size > 50_000:
        logger.info("Using cached USGS earthquakes: %s", out_path)
        return "cached_real"

    # Quarter/half-year slices so each USGS query stays well below the 20,000-row limit
    if sample:
        slices = [
            ("2022-01-01", "2022-07-01"),
            ("2022-07-01", "2023-01-01"),
            ("2023-01-01", "2023-07-01"),
            ("2023-07-01", "2024-01-01"),
            ("2024-01-01", "2024-07-01"),
            ("2024-07-01", "2025-01-01"),
            ("2025-01-01", "2025-11-01"),
        ]
        min_mag = 3.5
    else:
        slices = [
            (f"{y}-{m1:02d}-01", f"{y}-{m2:02d}-01")
            for y in range(2019, 2025)
            for m1, m2 in [(1, 4), (4, 7), (7, 10)]
        ] + [(f"{y}-10-01", f"{y + 1}-01-01") for y in range(2019, 2025)]
        min_mag = 3.0

    frames: List[pd.DataFrame] = []
    try:
        for start, end in tqdm(slices, desc="Downloading USGS earthquakes"):
            try:
                resp = request_with_retries(
                    "https://earthquake.usgs.gov/fdsnws/event/1/query",
                    params={
                        "format": "csv",
                        "starttime": start,
                        "endtime": end,
                        "minmagnitude": min_mag,
                        "limit": 12000,
                    },
                    timeout=35,
                )
                df_chunk = pd.read_csv(StringIO(resp.text))
                if not df_chunk.empty:
                    frames.append(df_chunk[["time", "latitude", "longitude", "depth", "mag", "place"]])
            except Exception as slice_exc:
                logger.warning("USGS slice %s..%s failed (%s), continuing...", start, end, slice_exc)
            time.sleep(0.8)
        if not frames:
            raise RuntimeError("Empty USGS catalog returned")
        df_all = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["time", "latitude", "longitude"])
        df_all.to_csv(out_path, index=False)
        logger.info("Saved %d USGS earthquakes to %s", len(df_all), out_path)
        return "real_usgs"
    except Exception as exc:
        logger.warning("USGS download failed (%s). Falling back to bundled sample catalog.", exc)
        sample_df = generate_sample_earthquakes()
        sample_df.to_csv(SAMPLE_DIR / "earthquakes_sample.csv", index=False)
        sample_df.to_csv(out_path, index=False)
        return "sample_fallback"


def download_cyclones(sample: bool) -> str:
    """Download NOAA IBTrACS tropical cyclone tracks."""
    out_path = RAW_DIR / "ibtracs_cyclones.csv"
    if out_path.exists() and out_path.stat().st_size > 50_000:
        logger.info("Using cached IBTrACS cyclones: %s", out_path)
        return "cached_real"

    url = (
        "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.last3years.list.v04r01.csv"
        if sample
        else "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.since1980.list.v04r01.csv"
    )
    try:
        logger.info("Downloading NOAA IBTrACS (%s)...", "last3years" if sample else "since1980")
        resp = request_with_retries(url, timeout=60, stream=True)
        tmp_path = RAW_DIR / "ibtracs_raw_tmp.csv"
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
        # Skip row 1 (units row) in IBTrACS CSV
        df = pd.read_csv(
            tmp_path,
            skiprows=[1],
            usecols=lambda c: c in {"SID", "ISO_TIME", "BASIN", "LAT", "LON", "WMO_WIND", "WMO_PRES", "USA_WIND", "USA_PRES"},
            low_memory=False,
        )
        if "WMO_WIND" not in df.columns and "USA_WIND" in df.columns:
            df["WMO_WIND"] = df["USA_WIND"]
        elif "USA_WIND" in df.columns:
            df["WMO_WIND"] = pd.to_numeric(df["WMO_WIND"], errors="coerce").fillna(
                pd.to_numeric(df["USA_WIND"], errors="coerce")
            )
        if "USA_PRES" in df.columns:
            df["WMO_PRES"] = pd.to_numeric(df.get("WMO_PRES"), errors="coerce").fillna(
                pd.to_numeric(df["USA_PRES"], errors="coerce")
            )
        df = df.dropna(subset=["LAT", "LON", "ISO_TIME"])
        if sample and len(df) > 40000:
            df = df.tail(40000)
        df.to_csv(out_path, index=False)
        tmp_path.unlink(missing_ok=True)
        logger.info("Saved %d IBTrACS track points to %s", len(df), out_path)
        return "real_ibtracs"
    except Exception as exc:
        logger.warning("IBTrACS download failed (%s). Falling back to sample cyclone tracks.", exc)
        sample_df = generate_sample_cyclones()
        sample_df.to_csv(SAMPLE_DIR / "cyclones_sample.csv", index=False)
        sample_df.to_csv(out_path, index=False)
        return "sample_fallback"


def download_landslides(sample: bool) -> str:
    """Download NASA Global Landslide Catalog (COOLR) CSV."""
    out_path = RAW_DIR / "nasa_landslides.csv"
    if out_path.exists() and out_path.stat().st_size > 20_000:
        logger.info("Using cached landslides catalog: %s", out_path)
        return "cached_real"

    urls = [
        "https://data.nasa.gov/docs/legacy/Global_Landslide_Catalog_Export/Global_Landslide_Catalog_Export_rows.csv",
        "https://data.nasa.gov/api/views/dd9e-wu2v/rows.csv?accessType=DOWNLOAD",
    ]
    for url in urls:
        try:
            logger.info("Attempting NASA COOLR landslide catalog from %s", url)
            resp = request_with_retries(url, timeout=45)
            df = pd.read_csv(StringIO(resp.text), low_memory=False)
            lat_col = next((c for c in df.columns if c.lower() in ("latitude", "lat")), None)
            lon_col = next((c for c in df.columns if c.lower() in ("longitude", "lon", "long")), None)
            date_col = next((c for c in df.columns if "date" in c.lower()), None)
            if not (lat_col and lon_col and date_col):
                raise RuntimeError("Unexpected COOLR columns")
            clean = pd.DataFrame(
                {
                    "event_id": df.get("event_id", pd.Series(range(len(df)))),
                    "event_date": pd.to_datetime(df[date_col], errors="coerce").dt.strftime("%Y-%m-%d"),
                    "latitude": pd.to_numeric(df[lat_col], errors="coerce"),
                    "longitude": pd.to_numeric(df[lon_col], errors="coerce"),
                    "landslide_trigger": df.get("landslide_trigger", "unknown"),
                    "country_name": df.get("country_name", "Unknown"),
                }
            ).dropna(subset=["event_date", "latitude", "longitude"])
            if sample and len(clean) > 2500:
                clean = clean.sort_values("event_date").tail(2500)
            clean.to_csv(out_path, index=False)
            logger.info("Saved %d NASA COOLR landslide events to %s", len(clean), out_path)
            return "real_nasa_coolr"
        except Exception as exc:
            logger.warning("NASA COOLR URL failed (%s): %s", url, exc)

    # Also check NASA NCCS ArcGIS FeatureServer
    try:
        logger.info("Attempting NASA NCCS COOLR GeoJSON endpoint...")
        resp = request_with_retries(
            "https://maps.nccs.nasa.gov/server/rest/services/global_landslide_catalog/MapServer/0/query",
            params={
                "where": "1=1",
                "outFields": "event_id,event_date,latitude,longitude,landslide_trigger,country_name",
                "resultRecordCount": 2500 if sample else 5000,
                "f": "json",
            },
            timeout=45,
        )
        feats = resp.json().get("features") or []
        if feats:
            rows = []
            for f in feats:
                attrs = f.get("attributes") or {}
                ev_dt = attrs.get("event_date")
                if ev_dt is None:
                    continue
                if isinstance(ev_dt, (int, float)):
                    dt_str = datetime.fromtimestamp(ev_dt / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                else:
                    dt_str = str(ev_dt)[:10]
                if attrs.get("latitude") is not None and attrs.get("longitude") is not None:
                    rows.append(
                        {
                            "event_id": attrs.get("event_id"),
                            "event_date": dt_str,
                            "latitude": float(attrs["latitude"]),
                            "longitude": float(attrs["longitude"]),
                            "landslide_trigger": attrs.get("landslide_trigger", "unknown"),
                            "country_name": attrs.get("country_name", "Unknown"),
                        }
                    )
            if rows:
                clean = pd.DataFrame(rows)
                clean.to_csv(out_path, index=False)
                logger.info("Saved %d NASA NCCS landslide events to %s", len(clean), out_path)
                return "real_nasa_coolr"
    except Exception as exc:
        logger.warning("NASA NCCS COOLR endpoint failed: %s", exc)

    logger.warning("All NASA COOLR mirrors unreachable. Falling back to bundled sample landslide catalog.")
    sample_df = generate_sample_landslides()
    sample_df.to_csv(SAMPLE_DIR / "landslides_sample.csv", index=False)
    sample_df.to_csv(out_path, index=False)
    return "sample_fallback"


def download_flood_timeseries(sample: bool) -> str:
    """Download Open-Meteo Archive weather + GloFAS river discharge for global stations."""
    out_path = RAW_DIR / "flood_timeseries.csv"
    if out_path.exists() and out_path.stat().st_size > 50_000:
        logger.info("Using cached flood timeseries: %s", out_path)
        return "cached_real"

    stations = GLOBAL_FLOOD_STATIONS[:10] if sample else GLOBAL_FLOOD_STATIONS
    start_date = "2022-06-01" if sample else "2021-01-01"
    end_date = "2025-10-31"

    # Fetch GDACS historical flood events if available for matching
    gdacs_floods: List[dict] = []
    try:
        g_resp = request_with_retries(
            "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH",
            params={"fromDate": start_date, "toDate": end_date, "eventlist": "FL", "alertlevel": "Orange;Red"},
            timeout=25,
        )
        for feat in (g_resp.json() or {}).get("features") or []:
            props = feat.get("properties") or {}
            coords = (feat.get("geometry") or {}).get("coordinates") or []
            if len(coords) >= 2:
                gdacs_floods.append(
                    {
                        "lat": float(coords[1]),
                        "lon": float(coords[0]),
                        "fromdate": str(props.get("fromdate") or "")[:10],
                    }
                )
        logger.info("Fetched %d GDACS historical flood events", len(gdacs_floods))
    except Exception as exc:
        logger.warning("GDACS historical flood query failed (%s); using GloFAS+rain proxy labels.", exc)

    rows: List[dict] = []
    try:
        for st in tqdm(stations, desc="Downloading Open-Meteo Archive & GloFAS"):
            arch = request_with_retries(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": st["lat"],
                    "longitude": st["lon"],
                    "start_date": start_date,
                    "end_date": end_date,
                    "daily": "precipitation_sum",
                    "hourly": "soil_moisture_0_to_7cm",
                    "timezone": "UTC",
                },
                timeout=30,
            ).json()

            flood = request_with_retries(
                "https://flood-api.open-meteo.com/v1/flood",
                params={
                    "latitude": st["lat"],
                    "longitude": st["lon"],
                    "start_date": start_date,
                    "end_date": end_date,
                    "daily": "river_discharge",
                },
                timeout=30,
            ).json()

            w_daily = arch.get("daily") or {}
            w_dates = w_daily.get("time") or []
            w_rain = w_daily.get("precipitation_sum") or []

            # Average hourly soil moisture to daily
            h_times = (arch.get("hourly") or {}).get("time") or []
            h_soil = (arch.get("hourly") or {}).get("soil_moisture_0_to_7cm") or []
            soil_by_day: Dict[str, List[float]] = {}
            for ts, sv in zip(h_times, h_soil):
                if sv is not None:
                    soil_by_day.setdefault(ts[:10], []).append(float(sv))

            f_daily = flood.get("daily") or {}
            f_dates = f_daily.get("time") or []
            f_q = f_daily.get("river_discharge") or []
            q_map = {d: float(q) for d, q in zip(f_dates, f_q) if q is not None}

            for d, r in zip(w_dates, w_rain):
                sm_list = soil_by_day.get(d)
                soil_val = sum(sm_list) / len(sm_list) if sm_list else 0.25
                q_val = q_map.get(d, 0.0)
                gdacs_hit = 0
                for gf in gdacs_floods:
                    if gf["fromdate"] == d and abs(gf["lat"] - st["lat"]) < 2.5 and abs(gf["lon"] - st["lon"]) < 2.5:
                        gdacs_hit = 1
                        break
                rows.append(
                    {
                        "station": st["name"],
                        "date": d,
                        "lat": st["lat"],
                        "lon": st["lon"],
                        "elevation_m": st["elev"],
                        "rain_mm": float(r) if r is not None else 0.0,
                        "discharge_m3s": float(q_val),
                        "soil_moisture": round(float(soil_val), 4),
                        "gdacs_flood": gdacs_hit,
                    }
                )
            time.sleep(0.25)

        if not rows:
            raise RuntimeError("No station rows downloaded")
        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)
        logger.info("Saved %d flood timeseries rows across %d stations", len(df), len(stations))
        return "real_open_meteo_glofas_proxy"
    except Exception as exc:
        logger.warning("Open-Meteo flood download failed (%s). Falling back to sample timeseries.", exc)
        sample_df = generate_sample_flood_timeseries()
        sample_df.to_csv(SAMPLE_DIR / "flood_sample.csv", index=False)
        sample_df.to_csv(out_path, index=False)
        return "sample_fallback"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download HazardWatch AI training datasets.")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Download smaller dataset slices so pipeline completes in minutes.",
    )
    args = parser.parse_args()
    ensure_dirs()

    manifest = {
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "sample_mode": bool(args.sample),
        "sources": {
            "earthquake": download_earthquakes(sample=args.sample),
            "cyclone": download_cyclones(sample=args.sample),
            "landslide": download_landslides(sample=args.sample),
            "flood": download_flood_timeseries(sample=args.sample),
        },
    }
    manifest_path = RAW_DIR / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Download manifest written to %s:\n%s", manifest_path, json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
