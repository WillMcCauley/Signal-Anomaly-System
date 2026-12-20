from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from .config import MIN_HISTORY, MODEL_DIR, NASA_COLUMNS, PROCESSED_DIR
from .decision_support import Alert, explain_row
from .features import full_history_features
from .train_baseline import anomaly_scores


def load_artifacts() -> dict:
    context = joblib.load(MODEL_DIR / "decision_support_context.joblib")
    if context.get("score_version") != 2:
        raise RuntimeError("Incompatible scoring model. Rerun python -m src.evaluate --synthetic.")
    return {
        "baseline": joblib.load(MODEL_DIR / "baseline_isolation_forest.joblib"),
        "advanced": joblib.load(MODEL_DIR / "advanced_event_classifier.joblib"),
        "context": context,
    }


def score_features(features: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    """Use the same models, class names and validation threshold in every interface."""
    baseline, advanced = artifacts["baseline"], artifacts["advanced"]
    scores = anomaly_scores(baseline["model"], features, baseline["feature_columns"])
    model = advanced["model"]
    probabilities = pd.DataFrame(
        model.predict_proba(features[advanced["feature_columns"]]),
        columns=model.classes_,
        index=features.index,
    )
    out = features.copy()
    out["anomaly_score"] = scores
    out["anomaly_detected"] = scores >= artifacts["context"]["threshold"]
    out["predicted_event_type"] = probabilities.idxmax(axis=1)
    out["critical_risk_probability"] = probabilities["critical_failure_risk"]
    out["warning_probability"] = probabilities["degradation_warning"]
    return out


def score_frame(raw_df: pd.DataFrame, artifacts: dict | None = None) -> pd.DataFrame:
    features = full_history_features(raw_df)
    return score_features(features, artifacts or load_artifacts())


class InvalidHistory(ValueError):
    """The request cannot supply a complete, unambiguous feature window."""


def validate_history(df: pd.DataFrame) -> None:
    """Validate a single request before loading model files."""
    if len(df) < MIN_HISTORY:
        raise InvalidHistory(f"Provide at least {MIN_HISTORY} readings for a single engine.")
    if df["unit_id"].nunique() != 1:
        raise InvalidHistory("Provide readings from exactly one engine.")
    if not np.isfinite(df[NASA_COLUMNS].to_numpy(dtype=float)).all():
        raise InvalidHistory("All sensor and setting values must be finite.")
    if not df["cycle"].sort_values().diff().dropna().eq(1).all():
        raise InvalidHistory("Cycles must be unique and consecutive.")


def latest_alert_for_unit(unit_df: pd.DataFrame, artifacts: dict | None = None) -> Alert:
    validate_history(unit_df)
    artifacts = artifacts or load_artifacts()
    # Only the most recent complete window is needed to reproduce the latest score.
    latest = score_frame(unit_df.sort_values("cycle").tail(MIN_HISTORY), artifacts).iloc[-1]
    context = artifacts["context"]
    return explain_row(latest, context["baseline_medians"], context["baseline_stds"])


def score_saved_test_sample() -> dict:
    sample_path = PROCESSED_DIR / "test.csv"
    if not sample_path.exists():
        raise FileNotFoundError("Run python -m src.evaluate --synthetic first to create processed test data.")
    df = pd.read_csv(sample_path)
    unit_id = int(df["unit_id"].iloc[0])
    alert = latest_alert_for_unit(df[df["unit_id"] == unit_id])
    return alert.__dict__


if __name__ == "__main__":
    print(json.dumps(score_saved_test_sample(), indent=2))
