"""Alert threshold evaluation, safety recommendations, and alert analytics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from cardynex_core.config import ALERT_CRITICAL_THRESHOLD, ALERT_HIGH_THRESHOLD
from cardynex_core.schemas import AlertRecord, AlertReport, AlertTrigger


def evaluate_alert(risk_probability: float) -> Optional[AlertTrigger]:
    """Evaluate whether a risk probability triggers a Critical or High alert."""
    if risk_probability > ALERT_CRITICAL_THRESHOLD:
        return AlertTrigger(
            severity="Critical",
            message="Critical cardiovascular risk detected.",
        )
    if risk_probability > ALERT_HIGH_THRESHOLD:
        return AlertTrigger(
            severity="High",
            message="Elevated cardiovascular risk detected.",
        )
    return None


def generate_safety_recommendation(critical_count: int, high_count: int) -> str:
    """Generate an overall safety recommendation based on alert history counts."""
    if critical_count > 0:
        return (
            "Critical cardiovascular risk alerts detected. "
            "Immediate medical consultation is strongly recommended."
        )
    if high_count > 0:
        return (
            "Elevated cardiovascular health risks detected. "
            "Lifestyle monitoring and medical evaluation recommended."
        )
    return "No major cardiovascular risks currently detected. Continue regular monitoring."


def build_alert_report(username: str, alerts: Sequence[AlertRecord]) -> AlertReport:
    """Build a structured, frontend-independent alert analytics report."""
    if not alerts:
        return AlertReport(
            username=username,
            total_alerts=0,
            critical_count=0,
            high_count=0,
            severity_distribution={},
            safety_recommendation=generate_safety_recommendation(0, 0),
            timeline=[],
            alerts=[],
        )

    rows = [a.to_dict() for a in alerts]
    df = pd.DataFrame(rows)

    critical_count = int((df["severity"] == "Critical").sum())
    high_count = int((df["severity"] == "High").sum())
    severity_distribution = {
        str(k): int(v) for k, v in df["severity"].value_counts().items()
    }

    timeline_df = df.copy()
    timeline_df["_parsed_ts"] = pd.to_datetime(timeline_df["timestamp"], errors="coerce")
    timeline_df = timeline_df.sort_values(by="_parsed_ts", kind="mergesort")
    timeline: List[Dict[str, Any]] = [
        {
            "timestamp": str(row["timestamp"]),
            "severity": str(row["severity"]),
            "cumulative_count": idx + 1,
        }
        for idx, (_, row) in enumerate(timeline_df.iterrows())
    ]

    return AlertReport(
        username=username,
        total_alerts=int(len(df)),
        critical_count=critical_count,
        high_count=high_count,
        severity_distribution=severity_distribution,
        safety_recommendation=generate_safety_recommendation(critical_count, high_count),
        timeline=timeline,
        alerts=rows,
    )


def export_alert_report_csv(report: AlertReport) -> str:
    """Export an AlertReport's alert list to a CSV string."""
    if not report.alerts:
        return "id,username,timestamp,severity,message\n"
    df = pd.DataFrame(report.alerts)
    return df.to_csv(index=False)
