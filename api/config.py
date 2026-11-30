"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_models_dir() -> Path:
    api_models = Path(__file__).resolve().parent / "models"
    ml_models = Path(__file__).resolve().parent.parent / "ml" / "models"
    if (api_models / "metrics.json").exists():
        return api_models
    if (ml_models / "metrics.json").exists():
        return ml_models
    return api_models


class Settings(BaseSettings):
    """Runtime settings for the HazardWatch AI / Alertify FastAPI backend."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Alertify — HazardWatch AI API"
    app_version: str = "1.0.0"

    allowed_origins_raw: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        alias="ALLOWED_ORIGINS",
    )
    cache_ttl_seconds: int = Field(default=600, alias="CACHE_TTL_SECONDS", ge=10, le=86400)
    rate_limit_per_minute: int = Field(default=60, alias="RATE_LIMIT_PER_MINUTE", ge=5, le=2000)
    request_timeout_seconds: float = Field(default=8.0, ge=1.0, le=30.0)
    max_retries: int = Field(default=2, ge=0, le=5)

    # Optional external API keys (never required)
    openweather_api_key: str = Field(default="", alias="OPENWEATHER_API_KEY")
    nasa_earthdata_token: str = Field(default="", alias="NASA_EARTHDATA_TOKEN")
    nasa_firms_map_key: str = Field(default="", alias="NASA_FIRMS_MAP_KEY")

    models_dir: str = Field(default_factory=lambda: str(_default_models_dir()))
    port: int = Field(default=8000, alias="PORT")

    @property
    def allowed_origins(self) -> List[str]:
        raw = (self.allowed_origins_raw or "").strip()
        if not raw:
            return ["http://localhost:3000"]
        if raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    @property
    def resolved_models_dir(self) -> Path:
        env_dir = os.environ.get("MODELS_DIR")
        if env_dir:
            return Path(env_dir)
        return Path(self.models_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
