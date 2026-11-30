"""FastAPI entrypoint for Alertify — HazardWatch AI."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from cache import SlidingWindowRateLimiter, TTLCache
from config import Settings, get_settings
from fetchers import search_places
from models import ModelRegistry, get_model_registry
from predictor import generate_prediction
from schemas import GeocodeResponse, HealthResponse, PredictResponse

logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
)
logger = logging.getLogger("hazardwatch.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.http_client = httpx.AsyncClient(
        headers={"User-Agent": "Alertify-HazardWatchAI/1.0"},
        follow_redirects=True,
    )
    app.state.cache = TTLCache(ttl_seconds=settings.cache_ttl_seconds, max_size=512)
    app.state.rate_limiter = SlidingWindowRateLimiter(
        max_requests_per_minute=settings.rate_limit_per_minute
    )
    app.state.registry = get_model_registry()
    logger.info(
        "Started Alertify API; loaded models=%s demo_mode=%s",
        app.state.registry.loaded_hazards,
        app.state.registry.demo_mode,
    )
    try:
        yield
    finally:
        await app.state.http_client.aclose()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Educational multi-hazard risk assessment API (Earthquake, Flood, Cyclone, Landslide).",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def rate_limit_and_log(request: Request, call_next):
        start = time.perf_counter()
        client_ip = request.client.host if request.client else "unknown"
        limiter: Optional[SlidingWindowRateLimiter] = getattr(request.app.state, "rate_limiter", None)
        if limiter is not None and request.url.path not in ("/health", "/docs", "/openapi.json"):
            allowed = await limiter.allow(client_ip)
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Please wait a moment and try again.",
                )
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "method=%s path=%s status=%d latency_ms=%.1f ip=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            client_ip,
        )
        return response

    def _get_registry(request: Request) -> ModelRegistry:
        return request.app.state.registry

    def _get_http(request: Request) -> httpx.AsyncClient:
        return request.app.state.http_client

    def _get_cache(request: Request) -> TTLCache:
        return request.app.state.cache

    @app.get("/health", response_model=HealthResponse)
    async def health(
        registry: ModelRegistry = Depends(_get_registry),
        cfg: Settings = Depends(get_settings),
    ) -> HealthResponse:
        loaded = registry.loaded_hazards
        return HealthResponse(
            status="ok" if len(loaded) == 4 else "degraded",
            app=cfg.app_name,
            version=cfg.app_version,
            models_loaded=loaded,
            demo_mode=registry.demo_mode,
        )

    @app.get("/geocode", response_model=GeocodeResponse)
    async def geocode(
        q: str = Query(..., min_length=2, max_length=120, description="Place name to search"),
        limit: int = Query(default=6, ge=1, le=12),
        client: httpx.AsyncClient = Depends(_get_http),
        cache: TTLCache = Depends(_get_cache),
        cfg: Settings = Depends(get_settings),
    ) -> GeocodeResponse:
        cache_key = f"geocode:{q.strip().lower()}:{limit}"
        cached = await cache.get(cache_key)
        if cached is not None:
            return GeocodeResponse(**cached)

        results, status = await search_places(
            client,
            query=q,
            limit=limit,
            timeout=cfg.request_timeout_seconds,
            max_retries=cfg.max_retries,
            openweather_api_key=cfg.openweather_api_key,
        )
        if status == "failed" and not results:
            raise HTTPException(
                status_code=503,
                detail="Geocoding service temporarily unavailable. Try providing latitude and longitude.",
            )
        payload = {"query": q, "results": results}
        await cache.set(cache_key, payload, ttl_seconds=cfg.cache_ttl_seconds)
        return GeocodeResponse(**payload)

    @app.get("/predict", response_model=PredictResponse)
    async def predict(
        place: Optional[str] = Query(default=None, min_length=2, max_length=120),
        lat: Optional[float] = Query(default=None, ge=-90.0, le=90.0),
        lon: Optional[float] = Query(default=None, ge=-180.0, le=180.0),
        name: Optional[str] = Query(default=None, max_length=120),
        country: Optional[str] = Query(default=None, max_length=120),
        client: httpx.AsyncClient = Depends(_get_http),
        cache: TTLCache = Depends(_get_cache),
        registry: ModelRegistry = Depends(_get_registry),
        cfg: Settings = Depends(get_settings),
    ) -> PredictResponse:
        if place is None and (lat is None or lon is None):
            raise HTTPException(
                status_code=422,
                detail="Provide either 'place' (e.g. ?place=Ranchi) or both 'lat' and 'lon'.",
            )

        if lat is not None and lon is not None:
            resolved_loc = {
                "name": name or place or f"Location ({lat:.2f}, {lon:.2f})",
                "country": country or "Coordinates",
                "lat": float(lat),
                "lon": float(lon),
            }
        else:
            assert place is not None
            geo_cache_key = f"geocode:{place.strip().lower()}:1"
            geo_cached = await cache.get(geo_cache_key)
            if geo_cached and geo_cached.get("results"):
                candidates = geo_cached["results"]
                geo_status = "ok"
            else:
                candidates, geo_status = await search_places(
                    client,
                    query=place,
                    limit=1,
                    timeout=cfg.request_timeout_seconds,
                    max_retries=cfg.max_retries,
                    openweather_api_key=cfg.openweather_api_key,
                )
            if geo_status == "failed" and not candidates:
                raise HTTPException(
                    status_code=503,
                    detail="Unable to geocode place name right now. Try coordinates (?lat=..&lon=..).",
                )
            if not candidates:
                raise HTTPException(
                    status_code=404,
                    detail=f"No matching location found for '{place}'.",
                )
            resolved_loc = candidates[0]

        pred_cache_key = f"predict:{resolved_loc['lat']:.2f}:{resolved_loc['lon']:.2f}"
        cached_pred = await cache.get(pred_cache_key)
        if cached_pred is not None:
            # Preserve exact requested label if user selected a specific name
            resp_copy = dict(cached_pred)
            resp_copy["location"] = {
                **cached_pred["location"],
                "name": resolved_loc["name"],
                "country": resolved_loc.get("country", cached_pred["location"]["country"]),
            }
            return PredictResponse(**resp_copy)

        result = await generate_prediction(client, cfg, registry, resolved_loc)
        await cache.set(pred_cache_key, result, ttl_seconds=cfg.cache_ttl_seconds)
        return PredictResponse(**result)

    @app.get("/model-info")
    async def model_info(registry: ModelRegistry = Depends(_get_registry)):
        return registry.metrics

    return app


app = create_app()
