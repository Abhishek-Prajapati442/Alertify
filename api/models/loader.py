"""Loads trained LightGBM + calibrated models and SHAP TreeExplainers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from config import get_settings
from features import (
    FEATURE_HUMAN_LABELS,
    FEATURE_LISTS,
    HAZARD_TYPES,
    INLAND_CYCLONE_THRESHOLD_KM,
    score_to_risk_level,
)

logger = logging.getLogger("hazardwatch.models")


def _apply_calibrator(calibrator: Any, calibrator_type: str, raw_prob: float) -> float:
    eps = 1e-6
    clipped = np.array([min(1.0 - eps, max(eps, float(raw_prob)))], dtype=np.float64)
    if calibrator_type == "isotonic":
        return float(np.clip(calibrator.predict(clipped)[0], 0.001, 0.999))
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return float(np.clip(calibrator.predict_proba(logits)[0, 1], 0.001, 0.999))


def _extract_positive_shap(shap_values: Any, n_features: int) -> np.ndarray:
    """Normalize SHAP output across LightGBM / SHAP version formats to 1D array."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[-1], dtype=np.float64)
    else:
        arr = np.asarray(shap_values, dtype=np.float64)

    if arr.ndim == 3:
        # shape (1, n_features, 2) -> positive class index 1
        return arr[0, :, -1]
    if arr.ndim == 2:
        return arr[0, :n_features]
    return arr[:n_features]


class ModelRegistry:
    """In-memory registry for all 4 hazard models and honest training metrics."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        settings = get_settings()
        self.models_dir = models_dir or settings.resolved_models_dir
        self.artifacts: Dict[str, Dict[str, Any]] = {}
        self.metrics: Dict[str, Any] = {}
        self.demo_mode: bool = False
        self.load()

    def load(self) -> None:
        self.artifacts.clear()
        metrics_path = self.models_dir / "metrics.json"
        if metrics_path.exists():
            try:
                self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                self.demo_mode = bool(self.metrics.get("demo_mode", False))
            except Exception as exc:
                logger.warning("Failed to load metrics.json: %s", exc)
                self.metrics = {}
        else:
            self.metrics = {
                "version": "0.0.0",
                "trained_at": "unavailable",
                "trained_on": "not_loaded",
                "demo_mode": True,
                "hazards": {},
            }
            self.demo_mode = True

        for hazard in HAZARD_TYPES:
            model_path = self.models_dir / f"{hazard}.joblib"
            if model_path.exists():
                try:
                    art = joblib.load(model_path)
                    self.artifacts[hazard] = art
                    if art.get("is_demo_model"):
                        self.demo_mode = True
                except Exception as exc:
                    logger.error("Failed loading %s: %s", model_path, exc)
            else:
                logger.warning("Model file missing: %s", model_path)

    @property
    def loaded_hazards(self) -> List[str]:
        return list(self.artifacts.keys())

    def predict_hazard(
        self,
        hazard: str,
        feature_dict: Dict[str, float],
    ) -> Tuple[float, str, List[Dict[str, Any]]]:
        """Run calibrated ML inference + SHAP top-3 factors for one hazard."""
        art = self.artifacts.get(hazard)
        feature_names = FEATURE_LISTS[hazard]

        if art is None:
            # Graceful fallback if model artifact missing
            return 10.0, "Very Low", [
                {
                    "label": "Model artifact unavailable (fallback baseline)",
                    "impact": 0.0,
                    "direction": "decreases_risk",
                    "feature": feature_names[0],
                    "value": float(feature_dict.get(feature_names[0], 0.0)),
                }
            ]

        ordered_names = art.get("feature_names") or feature_names
        row_df = pd.DataFrame(
            [{name: float(feature_dict.get(name, 0.0)) for name in ordered_names}]
        )

        base_model = art["base_model"]
        calibrator = art["calibrator"]
        cal_type = art.get("calibrator_type", "platt")
        explainer = art.get("shap_explainer")

        raw_prob = float(base_model.predict_proba(row_df)[0, 1])
        cal_prob = _apply_calibrator(calibrator, cal_type, raw_prob)
        risk_percent = round(max(0.0, min(100.0, cal_prob * 100.0)), 1)

        top_factors: List[Dict[str, Any]] = []
        if explainer is not None:
            try:
                sv = explainer.shap_values(row_df)
                vals = _extract_positive_shap(sv, len(ordered_names))
                ranked = sorted(
                    zip(ordered_names, vals),
                    key=lambda item: abs(float(item[1])),
                    reverse=True,
                )[:3]
                for fname, sval in ranked:
                    s_float = float(sval)
                    top_factors.append(
                        {
                            "label": FEATURE_HUMAN_LABELS.get(fname, fname),
                            "impact": round(abs(s_float), 4),
                            "direction": "increases_risk" if s_float >= 0 else "decreases_risk",
                            "feature": fname,
                            "value": round(float(feature_dict.get(fname, 0.0)), 3),
                        }
                    )
            except Exception as exc:
                logger.warning("SHAP computation failed for %s: %s", hazard, exc)

        if not top_factors:
            top_factors = [
                {
                    "label": FEATURE_HUMAN_LABELS.get(ordered_names[0], ordered_names[0]),
                    "impact": 0.1,
                    "direction": "increases_risk",
                    "feature": ordered_names[0],
                    "value": round(float(feature_dict.get(ordered_names[0], 0.0)), 3),
                }
            ]

        # Enforce inland cyclone rule (> ~500 km from coast -> Very Low with explanation)
        if hazard == "cyclone" and float(feature_dict.get("cy_dist_coast_km", 0.0)) > INLAND_CYCLONE_THRESHOLD_KM:
            risk_percent = round(min(risk_percent, 2.5), 1)
            inland_factor = {
                "label": (
                    f"Inland location ({feature_dict['cy_dist_coast_km']:.0f} km from coast; "
                    "tropical cyclones weaken rapidly over land)"
                ),
                "impact": 1.0,
                "direction": "decreases_risk",
                "feature": "cy_dist_coast_km",
                "value": round(float(feature_dict["cy_dist_coast_km"]), 1),
            }
            top_factors = [inland_factor] + [
                f for f in top_factors if f.get("feature") != "cy_dist_coast_km"
            ][:2]

        risk_level = score_to_risk_level(risk_percent)
        return risk_percent, risk_level, top_factors


_registry: Optional[ModelRegistry] = None


def get_model_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry
