"""
Ensemble ML model wrapper for ClaimGuard.

Trained offline via `manage.py train_model` and loaded at scoring time.
Falls back gracefully when no artefact exists (rules-only scoring).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
from django.conf import settings
from sklearn.ensemble import IsolationForest, RandomForestClassifier

logger = logging.getLogger(__name__)

# Default untrained model parameters — conservative for small demo datasets.
DEFAULT_CONTAMINATION = 0.1
DEFAULT_ESTIMATORS = 100
MODEL_VERSION = "ensemble_rf_v1"


def _default_model_path() -> Path:
    """Resolve the on-disk path for the serialised model artefact."""
    try:
        from claimguard.apps import ClaimGuardConfig

        rel = ClaimGuardConfig.model_path
    except Exception:
        rel = "claimguard/ml_artifacts/ensemble_rf.joblib"

    base = Path(getattr(settings, "BASE_DIR", Path.cwd()))
    return base / rel


def train_isolation_forest(
    feature_matrix: np.ndarray,
    contamination: float = DEFAULT_CONTAMINATION,
) -> IsolationForest:
    """
    Fit a new Isolation Forest on the supplied feature matrix.
    """
    model = IsolationForest(
        n_estimators=DEFAULT_ESTIMATORS,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(feature_matrix)
    return model


def train_supervised_classifier(
    feature_matrix: np.ndarray,
    labels: np.ndarray,
) -> RandomForestClassifier:
    """
    Fit a supervised classifier on labeled claim features.

    Uses the same feature set as the Isolation Forest, but learns fraud
    probability from labeled real and synthetic claims.
    """
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(feature_matrix, labels)
    return model


def save_model(model_bundle: dict, path: Optional[Path] = None) -> Path:
    """Persist a trained model bundle to disk, creating parent dirs as needed."""
    dest = path or _default_model_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, dest)
    logger.info("ClaimGuard model saved to %s", dest)
    return dest


def load_model(path: Optional[Path] = None) -> Optional[dict]:
    """Load a serialised model bundle, or None if the artefact is missing."""
    dest = path or _default_model_path()
    if not dest.exists():
        logger.warning("ClaimGuard ML model not found at %s — rules-only mode.", dest)
        return None
    return joblib.load(dest)


FEATURE_NAMES = [
    "claimed_total",
    "item_count",
    "service_count",
    "total_line_items",
    "avg_item_price",
    "avg_service_price",
    "submission_lag_days",
    "same_day_other_facilities",
    "duplicate_code_count",
    "facility_30d_claim_count",
    "visit_duration_days",
]


def _explain_features(feature_vector: list, supervised_model: RandomForestClassifier) -> list[str]:
    """Return the top 2 plain-language reasons from the supervised model."""
    if not hasattr(supervised_model, "feature_importances_"):
        return []

    importances = np.array(supervised_model.feature_importances_)
    if importances.sum() == 0:
        return []

    sorted_indices = np.argsort(importances)[::-1]
    explanations = []
    for index in sorted_indices[:2]:
        name = FEATURE_NAMES[index]
        value = float(feature_vector[index])
        explanations.append(_feature_reason(name, value))

    return explanations


def _feature_reason(name: str, value: float) -> str:
    if name == "claimed_total":
        return f"Claim amount is {value:.0f} Tsh"
    if name == "item_count":
        return f"Claim has {int(value)} billed item(s)"
    if name == "service_count":
        return f"Claim has {int(value)} service entry(ies)"
    if name == "total_line_items":
        return (
            f"Claim includes {int(value)} total billed lines"
            if value < 20
            else "Claim includes an unusually high number of billed lines"
        )
    if name == "avg_item_price":
        return f"Average item price is {value:.0f} Tsh"
    if name == "avg_service_price":
        return f"Average service price is {value:.0f} Tsh"
    if name == "submission_lag_days":
        return f"Submitted {int(value)} days after service date"
    if name == "same_day_other_facilities":
        return (
            f"Patient has claims at {int(value) + 1} facilities on the same day"
            if value >= 1
            else "Single facility claim"
        )
    if name == "duplicate_code_count":
        return (
            f"Duplicate claim code found {int(value)} prior time(s)"
            if value >= 1
            else "No duplicate claim code"
        )
    if name == "facility_30d_claim_count":
        return f"Facility submitted {int(value)} claims in the last 30 days"
    if name == "visit_duration_days":
        return f"Visit duration is {int(value)} day(s)"
    return f"Feature {name} value {value:.2f}"


def anomaly_score(feature_vector: list, path: Optional[Path] = None) -> Tuple[Optional[float], str, list[str]]:
    """
    Score a single claim feature vector.

    Returns (ml_score_0_to_100, model_version, explanations).
    ml_score is None when no trained model is available.
    """
    bundle = load_model(path)
    if bundle is None:
        return None, "untrained", []

    anomaly_model = bundle.get("if_model") or bundle.get("model")
    supervised_model = bundle.get("supervised_model")
    version = bundle.get("version", MODEL_VERSION)

    X = np.array([feature_vector])
    raw_anomaly = float(anomaly_model.decision_function(X)[0])
    anomaly_score_100 = int(max(0, min(100, (0.5 - raw_anomaly) * 100)))

    if supervised_model is None:
        return anomaly_score_100, version, []

    fraud_proba = float(supervised_model.predict_proba(X)[0, 1])
    supervised_score = int(max(0, min(100, round(fraud_proba * 100))))
    explanations = _explain_features(feature_vector, supervised_model)

    # Primary score is the supervised fraud probability, but the Isolation
    # Forest provides an unsupervised second opinion. If the isolate forest
    # finds an anomalous claim the classifier undervalues, the combined score
    # can lift toward the anomaly signal.
    combined_score = int(max(supervised_score, 0.6 * supervised_score + 0.4 * anomaly_score_100))
    combined_score = max(0, min(100, combined_score))
    return combined_score, version, explanations
