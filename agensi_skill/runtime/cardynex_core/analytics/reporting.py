"""Frontend-independent healthcare analytics and multi-format report generation."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

import pandas as pd

from cardynex_core.analytics.risk import classify_risk_level, generate_monitoring_insight
from cardynex_core.config import ALERT_CRITICAL_THRESHOLD
from cardynex_core.schemas import HealthRecord, HealthReport


def build_health_report(
    username: str,
    records: Sequence[HealthRecord],
) -> HealthReport:
    """Compute cardiovascular analytics, distributions, and trends from health records."""
    if not records:
        return HealthReport(
            username=username,
            total_records=0,
            average_risk=0.0,
            max_heart_rate=0.0,
            average_heart_rate=0.0,
            average_blood_pressure=0.0,
            average_cholesterol=0.0,
            critical_events_count=0,
            latest_assessment=None,
            risk_level_distribution={},
            recommendation_distribution={},
            trends={
                "timestamps": [],
                "risk_probability": [],
                "heart_rate": [],
                "blood_pressure": [],
                "cholesterol": [],
            },
            records=[],
        )

    rows = [r.to_dict() for r in records]
    df = pd.DataFrame(rows)
    df["risk_level"] = df["risk_probability"].apply(lambda r: classify_risk_level(float(r)))

    critical_events_count = int((df["risk_probability"] > ALERT_CRITICAL_THRESHOLD).sum())
    latest = df.iloc[-1]
    latest_risk = float(latest["risk_probability"])

    latest_assessment: Dict[str, Any] = {
        "timestamp": str(latest["timestamp"]),
        "heart_rate": float(latest["heart_rate"]),
        "blood_pressure": float(latest["blood_pressure"]),
        "cholesterol": float(latest["cholesterol"]),
        "risk_probability": round(latest_risk, 4),
        "risk_level": str(latest["risk_level"]),
        "recommendation": str(latest["recommendation"]),
        "insight": generate_monitoring_insight(latest_risk),
    }

    trends: Dict[str, List[Any]] = {
        "timestamps": [str(t) for t in df["timestamp"].tolist()],
        "risk_probability": [round(float(v), 4) for v in df["risk_probability"].tolist()],
        "heart_rate": [float(v) for v in df["heart_rate"].tolist()],
        "blood_pressure": [float(v) for v in df["blood_pressure"].tolist()],
        "cholesterol": [float(v) for v in df["cholesterol"].tolist()],
    }

    return HealthReport(
        username=username,
        total_records=int(len(df)),
        average_risk=round(float(df["risk_probability"].mean()), 4),
        max_heart_rate=float(df["heart_rate"].max()),
        average_heart_rate=round(float(df["heart_rate"].mean()), 2),
        average_blood_pressure=round(float(df["blood_pressure"].mean()), 2),
        average_cholesterol=round(float(df["cholesterol"].mean()), 2),
        critical_events_count=critical_events_count,
        latest_assessment=latest_assessment,
        risk_level_distribution={
            str(k): int(v) for k, v in df["risk_level"].value_counts().items()
        },
        recommendation_distribution={
            str(k): int(v) for k, v in df["recommendation"].value_counts().items()
        },
        trends=trends,
        records=df.to_dict(orient="records"),
    )


def export_health_report_csv(report: HealthReport) -> str:
    """Export a HealthReport's records to a CSV string."""
    if not report.records:
        return (
            "id,username,timestamp,heart_rate,blood_pressure,"
            "cholesterol,risk_probability,recommendation,risk_level\n"
        )
    df = pd.DataFrame(report.records)
    return df.to_csv(index=False)


def export_health_report_json(report: HealthReport, indent: int = 2) -> str:
    """Export a HealthReport to formatted JSON."""
    return json.dumps(report.to_dict(), indent=indent)


def export_health_report_markdown(report: HealthReport) -> str:
    """Render a concise Markdown summary of a HealthReport (ideal for AI agents)."""
    lines = [
        f"# Cardiovascular Health Report — {report.username}",
        "",
        "## Overview",
        f"- **Total Records:** {report.total_records}",
        f"- **Average Risk Probability:** {report.average_risk:.2f}",
        f"- **Max Heart Rate:** {report.max_heart_rate:.0f} bpm (Avg: {report.average_heart_rate:.1f} bpm)",
        f"- **Average Blood Pressure:** {report.average_blood_pressure:.1f} mmHg",
        f"- **Average Cholesterol:** {report.average_cholesterol:.1f} mg/dL",
        f"- **Critical Events (>0.85):** {report.critical_events_count}",
    ]

    if report.latest_assessment:
        la = report.latest_assessment
        lines.extend(
            [
                "",
                "## Latest Assessment",
                f"- **Timestamp:** {la['timestamp']}",
                f"- **Risk Level:** {la['risk_level']} ({la['risk_probability']:.2f})",
                f"- **Recommendation:** {la['recommendation']}",
                f"- **Insight:** {la['insight']}",
            ]
        )

    if report.risk_level_distribution:
        lines.extend(["", "## Risk Distribution"])
        for level, count in report.risk_level_distribution.items():
            lines.append(f"- **{level}:** {count}")

    return "\n".join(lines) + "\n"
