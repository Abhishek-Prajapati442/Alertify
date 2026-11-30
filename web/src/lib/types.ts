export type RiskLevel = "Very Low" | "Low" | "Medium" | "High" | "Very High";
export type SourceStatus = "ok" | "degraded" | "failed";
export type HazardKey = "earthquake" | "flood" | "cyclone" | "landslide";

export interface GeocodeCandidate {
  name: string;
  country: string;
  lat: number;
  lon: number;
  admin1?: string | null;
  population?: number | null;
}

export interface GeocodeResponse {
  query: string;
  results: GeocodeCandidate[];
}

export interface FactorContribution {
  label: string;
  impact: number;
  direction: "increases_risk" | "decreases_risk";
  feature?: string | null;
  value?: number | null;
}

export interface HazardRiskResult {
  risk_percent: number;
  risk_level: RiskLevel;
  horizon_note: string;
  confidence_note: string;
  top_factors: FactorContribution[];
  live_context: Record<string, string | number | null | undefined>;
}

export interface ForecastTimelinePoint {
  date: string;
  flood_risk_percent: number;
  landslide_risk_percent: number;
  forecast_rain_mm: number;
}

export interface NearbyEarthquake {
  id: string;
  mag: number;
  place: string;
  depth_km: number;
  lat: number;
  lon: number;
  distance_km: number;
  time_iso: string;
}

export interface ActiveAlert {
  event_id: string;
  hazard_type: string;
  title: string;
  alert_level: string;
  lat?: number | null;
  lon?: number | null;
  distance_km?: number | null;
  url?: string | null;
}

export interface HazardMetrics {
  roc_auc: number;
  pr_auc: number;
  precision?: number;
  recall?: number;
  precision_at_0_5?: number;
  recall_at_0_5?: number;
  precision_at_0_25?: number;
  recall_at_0_25?: number;
  brier_score: number;
  calibration: string;
  scale_pos_weight: number;
  split_counts: {
    train: number;
    val: number;
    test: number;
  };
  test_positive_rate: number;
  test_window: {
    start: string;
    end: string;
  };
  is_demo_model: boolean;
  data_source?: string;
}

export interface ModelInfoResponse {
  version: string;
  trained_at?: string;
  trained_on: string;
  demo_mode: boolean;
  sample_mode?: boolean;
  split_strategy?: string;
  hazards: Record<string, HazardMetrics>;
}

export interface PredictResponse {
  location: {
    name: string;
    country: string;
    lat: number;
    lon: number;
    elevation: number;
  };
  generated_at: string;
  disclaimer: string;
  hazards: Record<HazardKey, HazardRiskResult>;
  forecast_timeline: ForecastTimelinePoint[];
  data_sources_status: Record<string, SourceStatus>;
  recent_earthquakes: NearbyEarthquake[];
  active_alerts: ActiveAlert[];
  model_info: {
    version: string;
    trained_on: string;
    demo_mode: boolean;
    metrics: Record<string, HazardMetrics>;
  };
}
