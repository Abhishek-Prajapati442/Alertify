"""03_train_models.py — Time-split LightGBM training, calibration, SHAP TreeExplainer, and metrics.

Outputs:
    ml/models/{hazard}.joblib
    ml/models/metrics.json
    (Also copied to api/models/ so the FastAPI service ships ready-to-run models)
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from common import API_MODELS_DIR, MODELS_DIR, PROCESSED_DIR, RAW_DIR, ensure_dirs
from hazard_features import FEATURE_LISTS, HAZARD_TYPES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ml.train")


def time_based_split(
    df: pd.DataFrame,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strictly sort by timestamp ascending and split into train / val / test."""
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    n = len(ordered)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return ordered.iloc[:i_train], ordered.iloc[i_train:i_val], ordered.iloc[i_val:]


def _fit_calibrator(raw_probs_val: np.ndarray, y_val: np.ndarray) -> Tuple[Any, str]:
    """Fit smooth Platt scaling (or Isotonic when val set is large and well-populated)."""
    eps = 1e-6
    clipped = np.clip(raw_probs_val, eps, 1.0 - eps)
    pos_count = int(np.sum(y_val))
    if len(np.unique(y_val)) < 2 or pos_count < 8:
        # Degenerate validation slice fallback: identity Platt scaling
        lr = LogisticRegression()
        lr.classes_ = np.array([0, 1])
        lr.coef_ = np.array([[1.0]])
        lr.intercept_ = np.array([0.0])
        return lr, "platt"

    # Use Isotonic only when validation split has abundant positives; otherwise smooth Platt scaling
    if len(y_val) >= 600 and pos_count >= 50:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(clipped, y_val)
        return iso, "isotonic"

    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0)
    lr.fit(logits, y_val)
    return lr, "platt"


def _apply_calibrator(calibrator: Any, calibrator_type: str, raw_probs: np.ndarray) -> np.ndarray:
    eps = 1e-6
    clipped = np.clip(raw_probs, eps, 1.0 - eps)
    if calibrator_type == "isotonic":
        return np.clip(calibrator.predict(clipped), 0.001, 0.999)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return np.clip(calibrator.predict_proba(logits)[:, 1], 0.001, 0.999)


def train_hazard_model(hazard: str, is_demo: bool) -> Dict[str, Any]:
    """Train, calibrate, explain, evaluate, and save a single hazard model."""
    csv_path = PROCESSED_DIR / f"{hazard}_features.csv.gz"
    df = pd.read_csv(csv_path)
    feature_names = FEATURE_LISTS[hazard]

    train_df, val_df, test_df = time_based_split(df)

    # Ensure test and train both have at least some positives/negatives if extreme skew
    if train_df["target"].nunique() < 2:
        raise RuntimeError(f"Training split for {hazard} has only one class!")

    X_train = train_df[feature_names].astype(np.float64)
    y_train = train_df["target"].to_numpy(dtype=np.int64)
    X_val = val_df[feature_names].astype(np.float64)
    y_val = val_df["target"].to_numpy(dtype=np.int64)
    X_test = test_df[feature_names].astype(np.float64)
    y_test = test_df["target"].to_numpy(dtype=np.int64)

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    scale_pos_weight = float(min(25.0, max(1.0, n_neg / max(1, n_pos))))

    # Physically grounded monotonic constraints per hazard
    monotone_map = {
        # eq: count_30, count_90, count_365, max_mag, depth, energy, b_val, days_since_m5, n_cnt, n_max
        "earthquake": [1, 1, 1, 1, 0, 1, 0, -1, 1, 1],
        # fl: r1, r3, r7, r30, f3, f7, sm, q, q_pct, elev
        "flood": [1, 1, 1, 1, 1, 1, 1, 1, 1, -1],
        # cy: sst, sin, cos, basin, dist_coast, wind, pres, dist_storm, abs_lat
        "cyclone": [1, 0, 0, 0, -1, 1, -1, -1, 0],
        # ls: slope, elev, r3, r7, r14, r30, sm, f3, f7
        "landslide": [1, 0, 1, 1, 1, 1, 1, 1, 1],
    }

    model = LGBMClassifier(
        n_estimators=180,
        learning_rate=0.05,
        num_leaves=23,
        max_depth=5,
        min_child_samples=20,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        monotone_constraints=monotone_map.get(hazard),
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    raw_val = model.predict_proba(X_val)[:, 1]
    calibrator, cal_type = _fit_calibrator(raw_val, y_val)

    raw_test = model.predict_proba(X_test)[:, 1]
    cal_test = _apply_calibrator(calibrator, cal_type, raw_test)

    # Honest metrics on strictly held-out future test split
    if len(np.unique(y_test)) >= 2:
        roc_auc = float(roc_auc_score(y_test, cal_test))
        pr_auc = float(average_precision_score(y_test, cal_test))
    else:
        roc_auc = 0.5
        pr_auc = float(np.mean(y_test))

    preds_bin = (cal_test >= 0.5).astype(int)
    precision = float(precision_score(y_test, preds_bin, zero_division=0))
    recall = float(recall_score(y_test, preds_bin, zero_division=0))
    preds_25 = (cal_test >= 0.25).astype(int)
    precision_25 = float(precision_score(y_test, preds_25, zero_division=0))
    recall_25 = float(recall_score(y_test, preds_25, zero_division=0))
    brier = float(brier_score_loss(y_test, cal_test))

    explainer = shap.TreeExplainer(model)

    artifact = {
        "hazard": hazard,
        "feature_names": feature_names,
        "base_model": model,
        "calibrator": calibrator,
        "calibrator_type": cal_type,
        "shap_explainer": explainer,
        "is_demo_model": is_demo,
    }
    out_joblib = MODELS_DIR / f"{hazard}.joblib"
    joblib.dump(artifact, out_joblib, compress=3)

    metrics = {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "precision_at_0_25": round(precision_25, 4),
        "recall_at_0_25": round(recall_25, 4),
        "brier_score": round(brier, 4),
        "calibration": cal_type,
        "scale_pos_weight": round(scale_pos_weight, 2),
        "split_counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "test_positive_rate": round(float(np.mean(y_test)), 4),
        "test_window": {
            "start": str(test_df["timestamp"].min())[:10],
            "end": str(test_df["timestamp"].max())[:10],
        },
        "is_demo_model": is_demo,
    }
    logger.info(
        "[%s] ROC-AUC=%.4f PR-AUC=%.4f Prec=%.4f Rec=%.4f Brier=%.4f (%s, size=%.1f KB)",
        hazard,
        roc_auc,
        pr_auc,
        precision,
        recall,
        brier,
        "DEMO" if is_demo else "REAL",
        out_joblib.stat().st_size / 1024.0,
    )
    return metrics


def main() -> None:
    ensure_dirs()
    manifest_path = RAW_DIR / "download_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"sources": {}}
    )
    sources = manifest.get("sources") or {}

    all_metrics: Dict[str, Any] = {}
    any_demo = False
    for hazard in HAZARD_TYPES:
        src_tag = str(sources.get(hazard, "unknown"))
        is_demo = "fallback" in src_tag or src_tag == "unknown"
        if is_demo:
            any_demo = True
        m = train_hazard_model(hazard, is_demo=is_demo)
        m["data_source"] = src_tag
        all_metrics[hazard] = m

    summary = {
        "version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "trained_on": (
            "Real historical open datasets (with sample fallback on unreachable mirrors)"
            if any_demo
            else "Real historical open datasets (USGS, NOAA IBTrACS, NASA COOLR, Open-Meteo/GloFAS)"
        ),
        "demo_mode": any_demo,
        "sample_mode": bool(manifest.get("sample_mode", False)),
        "split_strategy": "Strict chronological time-based split (65% train / 15% calibration / 20% test)",
        "hazards": all_metrics,
    }

    metrics_path = MODELS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Sync models & metrics to api/models/ so API works standalone in Docker/Render
    for f in MODELS_DIR.glob("*.joblib"):
        shutil.copy2(f, API_MODELS_DIR / f.name)
    shutil.copy2(metrics_path, API_MODELS_DIR / "metrics.json")
    logger.info("Saved metrics and synced models to %s and %s", MODELS_DIR, API_MODELS_DIR)


if __name__ == "__main__":
    main()
