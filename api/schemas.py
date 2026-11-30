"""Pydantic schemas for Alertify / HazardWatch AI FastAPI responses."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

RiskLevel = Literal["Very Low", "Low", "Medium", "High", "Very High"]
SourceStatus = Literal["ok", "degraded", "failed"]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app: str
    version: str
    models_loaded: List[str]
    demo_mode: bool


class GeocodeCandidate(BaseModel):
    name: str
    country: str
    lat: float
    lon: float
    admin1: Optional[str] = None
    population: Optional[int] = None


class GeocodeResponse(BaseModel):
    query: str
    results: List[GeocodeCandidate]


class LocationInfo(BaseModel):
    name: str
    country: str
    lat: float
    lon: float
    elevation: float


class FactorContribution(BaseModel):
    label: str
    impact: float = Field(..., description="Magnitude of SHAP contribution")
    direction: Literal["increases_risk", "decreases_risk"]
    feature: Optional[str] = None
    value: Optional[float] = None


class HazardRiskResult(BaseModel):
    risk_percent: float = Field(..., ge=0.0, le=100.0)
    risk_level: RiskLevel
    horizon_note: str
    confidence_note: str
    top_factors: List[FactorContribution]
    live_context: Dict[str, Any]


class ForecastTimelinePoint(BaseModel):
    date: str
    flood_risk_percent: float = Field(..., ge=0.0, le=100.0)
    landslide_risk_percent: float = Field(..., ge=0.0, le=100.0)
    forecast_rain_mm: float = Field(..., ge=0.0)


class NearbyEarthquake(BaseModel):
    id: str
    mag: float
    place: str
    depth_km: float
    lat: float
    lon: float
    distance_km: float
    time_iso: str


class ActiveAlert(BaseModel):
    event_id: str
    hazard_type: str
    title: str
    alert_level: str
    lat: Optional[float] = None
    lon: Optional[float] = None
    distance_km: Optional[float] = None
    url: Optional[str] = None


class ModelSummaryInfo(BaseModel):
    version: str
    trained_on: str
    demo_mode: bool
    metrics: Dict[str, Any]


class PredictResponse(BaseModel):
    location: LocationInfo
    generated_at: str
    disclaimer: str
    hazards: Dict[str, HazardRiskResult]
    forecast_timeline: List[ForecastTimelinePoint]
    data_sources_status: Dict[str, SourceStatus]
    recent_earthquakes: List[NearbyEarthquake] = Field(default_factory=list)
    active_alerts: List[ActiveAlert] = Field(default_factory=list)
    model_info: ModelSummaryInfo
