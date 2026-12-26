"""Risk classification and clinical monitoring insight rules."""

from __future__ import annotations

from cardynex_core.config import (
    HEALTH_STATUS_CRITICAL_THRESHOLD,
    HEALTH_STATUS_HIGH_THRESHOLD,
    HEALTH_STATUS_MODERATE_THRESHOLD,
    RISK_LEVEL_HIGH_THRESHOLD,
    RISK_LEVEL_MODERATE_THRESHOLD,
)


def classify_risk_level(risk_probability: float) -> str:
    """Classify probability into High Risk, Moderate Risk, or Low Risk."""
    if risk_probability > RISK_LEVEL_HIGH_THRESHOLD:
        return "High Risk"
    if risk_probability > RISK_LEVEL_MODERATE_THRESHOLD:
        return "Moderate Risk"
    return "Low Risk"


def classify_health_status(risk_probability: float) -> str:
    """Classify probability into Critical, High, Moderate, or Stable status."""
    if risk_probability > HEALTH_STATUS_CRITICAL_THRESHOLD:
        return "Critical"
    if risk_probability > HEALTH_STATUS_HIGH_THRESHOLD:
        return "High"
    if risk_probability > HEALTH_STATUS_MODERATE_THRESHOLD:
        return "Moderate"
    return "Stable"


def generate_monitoring_insight(risk_probability: float) -> str:
    """Generate a frontend-independent monitoring insight summary."""
    if risk_probability > RISK_LEVEL_HIGH_THRESHOLD:
        return (
            "Elevated cardiovascular risk pattern detected. "
            "Continuous monitoring and medical consultation recommended."
        )
    if risk_probability > RISK_LEVEL_MODERATE_THRESHOLD:
        return (
            "Moderate cardiovascular risk trend detected. "
            "Lifestyle improvements may help reduce risk."
        )
    return "Cardiovascular indicators currently appear stable."
