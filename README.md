# Alertify — HazardWatch AI

> **Educational risk estimate. Not an official warning. Follow USGS, IMD, NDMA and local authorities.**

**Alertify** (powered by the **HazardWatch AI** multi-hazard engine) is a full-stack machine learning web application that estimates near-term risk of **Earthquake**, **Flood**, **Cyclone**, and **Landslide** for any location on Earth using free, keyless open geophysical APIs.

---

## Important Scientific Framing

- **Earthquakes cannot be predicted.** The Earthquake module produces a **probabilistic risk score** (e.g., *estimated probability of at least one M5.0+ earthquake within 100 km over the next 30 days*), derived from recent seismic clustering, Gutenberg-Richter b-value estimates, cumulative seismic energy, and neighboring cell activity—never a prediction of a specific event.
- All outputs are **educational risk estimates** with SHAP feature-attribution explanations and explicit upstream data-source confidence indicators.

---

## Architecture

```mermaid
flowchart LR
    U["User Browser (Alertify Next.js 14)"] -->|GET /geocode, /predict, /model-info| API["FastAPI Backend (Render / HF Spaces)"]
    API -->|TTL Cache + Rate Limiter| ORCH["Async Orchestrator (asyncio.gather, 8s timeout)"]
    ORCH --> USGS["USGS FDSN Earthquakes"]
    ORCH --> OMW["Open-Meteo Forecast & Archive"]
    ORCH --> OMF["Open-Meteo GloFAS Flood"]
    ORCH --> OME["Open-Meteo Elevation (5-pt Slope)"]
    ORCH --> OMM["Open-Meteo Marine (SST)"]
    ORCH --> GDACS["GDACS Active Alerts"]
    ORCH --> FEAT["Shared Feature Module (shared/hazard_features)"]
    FEAT --> ML["Calibrated LightGBM + SHAP TreeExplainer (.joblib)"]
    ML -->|Risk %, Top 3 Factors, 7-Day Timeline| API
```

---

## Monorepo Layout

```text
hazard-ai/
├── shared/
│   └── hazard_features/       # Single-source feature engineering shared by ml/ and api/
├── ml/
│   ├── 01_download_data.py    # Downloads USGS, NOAA IBTrACS, NASA COOLR, Open-Meteo/GloFAS
│   ├── 02_build_features.py   # Builds canonical feature matrices via shared/hazard_features
│   ├── 03_train_models.py     # Time-based split, LightGBM, Platt/Isotonic calibration, SHAP
│   ├── create_notebook.py     # Generates Colab-friendly Jupyter notebook
│   ├── notebooks/             # HazardWatch_ML_Pipeline.ipynb
│   └── models/                # Trained .joblib artifacts (<5 MB total) + metrics.json
├── api/
│   ├── main.py                # FastAPI app (/health, /geocode, /predict, /model-info)
│   ├── config.py              # Pydantic settings from env vars
│   ├── cache.py               # In-memory TTL cache + per-IP sliding-window rate limiter
│   ├── schemas.py             # Strict Pydantic response schemas
│   ├── predictor.py           # Concurrent multi-hazard orchestrator & 7-day timeline
│   ├── fetchers/              # Async httpx clients with retries, backoff & graceful fallback
│   ├── features/              # Thin re-export of shared/hazard_features
│   ├── models/                # Synced runtime .joblib models & loader
│   ├── tests/                 # Unit tests (respx-mocked) + optional live integration test
│   └── Dockerfile             # Lean Python 3.11-slim container (Render & HF Spaces ready)
├── web/
│   ├── src/app/               # Next.js 14 App Router pages (/ and /about)
│   ├── src/components/        # SearchBar, HazardCard, HazardMap (Leaflet), ForecastChart (Recharts)
│   ├── src/lib/               # API client & TypeScript types
│   ├── Dockerfile             # Production standalone Next.js build for Docker Compose
│   └── vercel.json            # Vercel deployment config
├── docker-compose.yml
├── render.yaml
└── .env.example
```

---

## Quick Start (Local Development — Zero API Keys Required)

### Option 1: Docker Compose (Recommended)

```bash
cd hazard-ai
cp .env.example .env
docker-compose up --build
```

- Web UI (Alertify): http://localhost:3000
- FastAPI docs: http://localhost:8000/docs

### Option 2: Run Backend and Frontend Separately

**1. Backend (FastAPI)**

```bash
cd hazard-ai
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r api/requirements-dev.txt
cd api
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

**2. Frontend (Next.js 14)**

```bash
cd hazard-ai/web
cp .env.example .env.local
npm install
npm run dev
```

Open http://localhost:3000 and search **Ranchi**, **Tokyo**, **Kathmandu**, or **Miami**.

---

## Running Tests

```bash
cd hazard-ai/api
# Unit tests (mocked upstreams via respx — works offline):
pytest -v -m "not integration"

# Optional live integration test (hits USGS, Open-Meteo, GDACS):
pytest -v -m integration
```

Frontend lint & build check:

```bash
cd hazard-ai/web
npm run lint
npm run build
```

---

## Running the ML Pipeline

Trained models (`*.joblib`) and `metrics.json` are already committed in `ml/models/` and `api/models/` so the API runs immediately after cloning. To retrain from scratch:

```bash
cd hazard-ai/ml
pip install -r requirements.txt

# 1. Download open datasets (--sample completes in ~2 minutes; omit for multi-year pull)
python 01_download_data.py --sample

# 2. Build features using shared/hazard_features
python 02_build_features.py --sample

# 3. Train time-split LightGBM + calibration + SHAP TreeExplainer and sync to api/models/
python 03_train_models.py
```

Or open `ml/notebooks/HazardWatch_ML_Pipeline.ipynb` directly in **Google Colab**.

### Modeling & Label Notes

- **Time-based splits**: Every model uses a strict chronological `65% train / 15% calibration / 20% test` split sorted by timestamp—never random shuffling on time-series data.
- **Class imbalance & calibration**: LightGBM uses `scale_pos_weight` during training, followed by Platt (logistic) or Isotonic calibration on the validation split.
- **Monotonic constraints**: Physically grounded monotonicity constraints prevent spurious inverse rules (e.g., higher rainfall or steeper terrain cannot reduce landslide probability; more seismic events cannot reduce earthquake risk).
- **Flood proxy labels**: Because global pixel-level historical flood archives (e.g., Dartmouth Flood Observatory shapefiles) are not always directly downloadable via API, flood training combines GDACS flood event matches with documented proxy labels (GloFAS river discharge >= 95th station percentile paired with heavy 7-day rainfall, or >= 90th percentile with extreme 7-day forecast rain).
- **Cyclone inland rule**: Locations more than `500 km` from the nearest coastline are capped at `Very Low` tropical cyclone risk with an explicit SHAP explanation.

---

## Deployment Guide

### 1. Deploy Backend on Render (Free Tier)

1. Push `hazard-ai/` to GitHub.
2. Create a new **Blueprint** or **Web Service** on [Render](https://render.com/) using `render.yaml` (`dockerContext: .`, `dockerfilePath: ./api/Dockerfile`).
3. Set environment variables in Render:
   - `ALLOWED_ORIGINS`: `https://<your-vercel-domain>.vercel.app,http://localhost:3000`
   - `CACHE_TTL_SECONDS`: `600`
   - `RATE_LIMIT_PER_MINUTE`: `60`
   - Optional keys (`OPENWEATHER_API_KEY`, `NASA_EARTHDATA_TOKEN`, `NASA_FIRMS_MAP_KEY`) left blank if unused.

### 2. Deploy Backend on Hugging Face Spaces (Docker)

1. Create a new **Space** with SDK = **Docker**.
2. Copy `api/`, `shared/`, and `api/Dockerfile` (moving `api/Dockerfile` to root `Dockerfile` or pointing Space to `api/Dockerfile`), and add Hugging Face YAML frontmatter to the Space `README.md` with `app_port: 7860`.
3. Set Space variable `PORT=7860` and `ALLOWED_ORIGINS=https://<your-vercel-domain>.vercel.app`.

### 3. Deploy Frontend on Vercel

1. Import `hazard-ai/web` as the **Root Directory** in [Vercel](https://vercel.com/).
2. Add environment variable:
   - `NEXT_PUBLIC_API_BASE_URL`: `https://<your-render-or-hf-api-url>` (no trailing slash).
3. Deploy (`vercel.json` is preconfigured for Next.js).

---

## Environment Variables

| Variable | Required | Default | Where to Obtain (Free) |
| --- | --- | --- | --- |
| `NEXT_PUBLIC_API_BASE_URL` | Yes (Web) | `http://localhost:8000` | Your deployed Render / HF Spaces API URL |
| `ALLOWED_ORIGINS` | Yes (API) | `http://localhost:3000,http://127.0.0.1:3000` | Your Vercel frontend origin(s), comma-separated |
| `CACHE_TTL_SECONDS` | No | `600` | In-memory TTL cache duration (seconds) |
| `RATE_LIMIT_PER_MINUTE` | No | `60` | Per-IP sliding window limit |
| `PORT` | No | `8000` | Auto-injected by Render; set `7860` on HF Spaces |
| `OPENWEATHER_API_KEY` | No (Optional) | `""` | Backup weather & geocoding: https://home.openweathermap.org/users/sign_up |
| `NASA_EARTHDATA_TOKEN` | No (Optional) | `""` | NASA Earthdata account: https://urs.earthdata.nasa.gov/users/new |
| `NASA_FIRMS_MAP_KEY` | No (Optional) | `""` | NASA FIRMS MAP key: https://firms.modaps.eosdis.nasa.gov/api/map_key/ |

---

## Free-Tier Limits, Cold Starts & Troubleshooting

- **Render Free Tier**: Spins down after 15 minutes of inactivity. The first request after sleep may take **30–55 seconds** (cold start); subsequent requests respond in ~2–5 seconds.
- **Upstream Rate Limits**: Open-Meteo and USGS are queried concurrently (`asyncio.gather`) with 8s timeouts, exponential backoff retries, and a 10-minute (`600s`) coordinate-rounded in-memory cache to stay well within free-tier fair-use limits.
- **Port 8000 Conflict on Windows**: If another local service uses port `8000`, run `uvicorn main:app --port 8001` and update `NEXT_PUBLIC_API_BASE_URL=http://localhost:8001` in `web/.env.local`.
- **Leaflet Map SSR Error**: `HazardMap` is loaded with `next/dynamic(..., { ssr: false })` so Leaflet never runs during Node SSR.
