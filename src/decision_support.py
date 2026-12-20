from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Alert:
    unit_id: int
    cycle: int
    anomaly_score: float
    anomaly_detected: bool
    critical_risk_probability: float
    warning_probability: float
    predicted_event_type: str
    severity: str
    recommended_action: str
    explanation: str
    contributing_signals: list[str]


def severity_from_event(event: str, anomaly_detected: bool) -> str:
    """Demo policy. A warning alone cannot escalate to a critical event."""
    if event == "critical_failure_risk":
        return "critical"
    if event == "degradation_warning":
        return "high"
    return "medium" if anomaly_detected else "low"


def action_from_severity(severity: str) -> str:
    return {
        "critical": "escalate and inspect immediately",
        "high": "inspect during next maintenance window",
        "medium": "monitor closely and compare against recent trend",
        "low": "continue routine monitoring",
    }[severity]


def explain_row(
    row: pd.Series,
    baseline_medians: dict[str, float],
    baseline_stds: dict[str, float],
    top_n: int = 4,
) -> Alert:
    """Rank deviations from training medians, not causal model attributions."""
    z_scores = []
    for column, median in baseline_medians.items():
        if column not in row:
            continue
        std = max(float(baseline_stds.get(column, 1.0)), 1e-6)
        deviation = abs(float(row[column]) - median) / std
        if np.isfinite(deviation):
            z_scores.append((column, deviation))

    top = sorted(z_scores, key=lambda item: item[1], reverse=True)[:top_n]
    contributing = [name for name, _ in top]
    event = str(row["predicted_event_type"])
    detected = bool(row["anomaly_detected"])
    severity = severity_from_event(event, detected)
    action = action_from_severity(severity)
    signal_text = ", ".join(contributing) if contributing else "none"
    explanation = (
        f"Predicted event: {event.replace('_', ' ')}. "
        f"Anomaly threshold reached: {'yes' if detected else 'no'}. "
        f"Largest deviations from training data: {signal_text}."
    )
    return Alert(
        unit_id=int(row["unit_id"]),
        cycle=int(row["cycle"]),
        anomaly_score=float(row["anomaly_score"]),
        anomaly_detected=detected,
        critical_risk_probability=float(row["critical_risk_probability"]),
        warning_probability=float(row["warning_probability"]),
        predicted_event_type=event,
        severity=severity,
        recommended_action=action,
        explanation=explanation,
        contributing_signals=contributing,
    )
