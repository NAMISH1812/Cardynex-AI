"""Wearable analytics: completeness scores, rolling averages, daily/weekly trends, and anomaly detection."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cardynex_core.config import ALERT_CRITICAL_THRESHOLD, HAZARD_FEATURE_COLUMNS
from cardynex_core.data.wearable import normalize_wearable_columns
from cardynex_core.schemas import (
    AnomalyReport,
    DataCompletenessReport,
    RollingAverageSeries,
    TrendBucket,
    WearableAnalyticsReport,
    WearableAnomaly,
    WearableBatchResult,
)

# Metrics tracked for rolling averages, trends, and statistical anomaly detection
ANALYTICS_METRIC_COLUMNS: Dict[str, str] = {
    "heart_rate": "thalach",
    "blood_pressure": "trestbps",
    "cholesterol": "chol",
    "risk_probability": "risk_probability",
}


def _quality_grade(score: float) -> str:
    if score >= 95.0:
        return "Excellent"
    if score >= 85.0:
        return "Good"
    if score >= 70.0:
        return "Fair"
    return "Poor"


def compute_data_completeness(
    raw_df: pd.DataFrame,
    required_columns: Sequence[str] = HAZARD_FEATURE_COLUMNS,
) -> DataCompletenessReport:
    """Score cell-level and row-level data completeness on raw (pre-cleaned) wearable data."""
    df = normalize_wearable_columns(raw_df)
    total_rows = int(len(df))
    req = list(required_columns)

    if total_rows == 0:
        return DataCompletenessReport(
            total_rows=0,
            valid_rows=0,
            incomplete_rows=0,
            overall_score=0.0,
            row_completeness_rate=0.0,
            column_scores={col: 0.0 for col in req},
            missing_counts={col: 0 for col in req},
            has_timestamps="timestamp" in df.columns,
            timestamp_completeness=0.0,
            quality_grade="Poor",
        )

    valid_mask_df = pd.DataFrame(index=df.index)
    column_scores: Dict[str, float] = {}
    missing_counts: Dict[str, int] = {}

    for col in req:
        if col in df.columns:
            numeric = pd.to_numeric(df[col], errors="coerce")
            is_valid = numeric.notna()
        else:
            is_valid = pd.Series(False, index=df.index)

        valid_mask_df[col] = is_valid
        valid_count = int(is_valid.sum())
        missing_counts[col] = total_rows - valid_count
        column_scores[col] = round((valid_count / total_rows) * 100.0, 2)

    valid_row_mask = valid_mask_df.all(axis=1)
    valid_rows = int(valid_row_mask.sum())
    incomplete_rows = total_rows - valid_rows

    total_cells = total_rows * len(req)
    valid_cells = int(valid_mask_df.to_numpy().sum())
    overall_score = round((valid_cells / total_cells) * 100.0, 2) if total_cells > 0 else 0.0
    row_completeness_rate = round((valid_rows / total_rows) * 100.0, 2)

    has_timestamps = "timestamp" in df.columns
    timestamp_completeness = 0.0
    if has_timestamps:
        parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        timestamp_completeness = round((int(parsed_ts.notna().sum()) / total_rows) * 100.0, 2)

    return DataCompletenessReport(
        total_rows=total_rows,
        valid_rows=valid_rows,
        incomplete_rows=incomplete_rows,
        overall_score=overall_score,
        row_completeness_rate=row_completeness_rate,
        column_scores=column_scores,
        missing_counts=missing_counts,
        has_timestamps=has_timestamps,
        timestamp_completeness=timestamp_completeness,
        quality_grade=_quality_grade(overall_score),
    )


def _resolve_timestamps(df: pd.DataFrame) -> Tuple[pd.Series, str]:
    """Return a UTC datetime Series and source flag ('provided' or 'inferred')."""
    if "timestamp" in df.columns:
        parsed = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        if parsed.notna().all():
            return parsed, "provided"
        if parsed.notna().any():
            # Fill isolated missing timestamps by forward/backward interpolation
            filled = parsed.ffill().bfill()
            return filled, "provided"

    # Infer sequential daily timestamps ending today (UTC) so daily/weekly trends always work
    n = len(df)
    end_day = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    inferred = [end_day - timedelta(days=(n - 1 - i)) for i in range(n)]
    return pd.Series(pd.to_datetime(inferred, utc=True), index=df.index), "inferred"


def compute_rolling_averages(
    df: pd.DataFrame,
    timestamps: pd.Series,
    windows: Sequence[int] = (3, 7),
) -> List[RollingAverageSeries]:
    """Compute rolling averages for key cardiovascular metrics across requested window sizes."""
    ts_strings = [ts.isoformat() for ts in timestamps]
    results: List[RollingAverageSeries] = []

    for window in windows:
        if window <= 0:
            raise ValueError(f"Rolling window must be positive, got {window}")
        for metric_name, col_name in ANALYTICS_METRIC_COLUMNS.items():
            if col_name not in df.columns:
                continue
            series = pd.to_numeric(df[col_name], errors="coerce").astype(float)
            rolled = series.rolling(window=window, min_periods=1).mean()
            values = [round(float(v), 4) for v in rolled.tolist()]
            results.append(
                RollingAverageSeries(
                    metric=metric_name,
                    window=int(window),
                    timestamps=ts_strings,
                    values=values,
                    latest_value=values[-1] if values else 0.0,
                    min_value=min(values) if values else 0.0,
                    max_value=max(values) if values else 0.0,
                )
            )

    return results


def _aggregate_trend_buckets(
    df: pd.DataFrame,
    period_labels: pd.Series,
) -> List[TrendBucket]:
    grouped_df = df.copy()
    grouped_df["_period"] = period_labels.values
    buckets: List[TrendBucket] = []

    for period, group in grouped_df.groupby("_period", sort=True):
        hr = group["thalach"].astype(float)
        bp = group["trestbps"].astype(float)
        chol = group["chol"].astype(float)
        risk = group["risk_probability"].astype(float)
        critical_count = int((risk > ALERT_CRITICAL_THRESHOLD).sum())

        buckets.append(
            TrendBucket(
                period=str(period),
                record_count=int(len(group)),
                avg_heart_rate=round(float(hr.mean()), 2),
                max_heart_rate=round(float(hr.max()), 2),
                min_heart_rate=round(float(hr.min()), 2),
                avg_blood_pressure=round(float(bp.mean()), 2),
                avg_cholesterol=round(float(chol.mean()), 2),
                avg_risk_probability=round(float(risk.mean()), 4),
                max_risk_probability=round(float(risk.max()), 4),
                critical_events_count=critical_count,
            )
        )

    return buckets


def compute_daily_and_weekly_trends(
    df: pd.DataFrame,
    timestamps: pd.Series,
) -> Tuple[List[TrendBucket], List[TrendBucket], Dict[str, str]]:
    """Aggregate wearable records into daily and weekly trend buckets plus trend directions."""
    daily_labels = timestamps.dt.strftime("%Y-%m-%d")
    iso_cal = timestamps.dt.isocalendar()
    weekly_labels = iso_cal["year"].astype(str) + "-W" + iso_cal["week"].astype(str).str.zfill(2)

    daily_trends = _aggregate_trend_buckets(df, daily_labels)
    weekly_trends = _aggregate_trend_buckets(df, weekly_labels)

    directions: Dict[str, str] = {}
    for metric_name, col_name in ANALYTICS_METRIC_COLUMNS.items():
        if col_name not in df.columns or len(df) < 2:
            directions[metric_name] = "stable"
            continue
        vals = df[col_name].astype(float).to_numpy()
        x = np.arange(len(vals), dtype=float)
        slope = float(np.polyfit(x, vals, 1)[0])
        scale = float(np.std(vals))
        threshold = max(scale * 0.05, 1e-4)
        if slope > threshold:
            directions[metric_name] = "increasing"
        elif slope < -threshold:
            directions[metric_name] = "decreasing"
        else:
            directions[metric_name] = "stable"

    return daily_trends, weekly_trends, directions


def detect_statistical_anomalies(
    df: pd.DataFrame,
    timestamps: Optional[pd.Series] = None,
    z_threshold: float = 2.0,
    iqr_multiplier: float = 1.5,
) -> AnomalyReport:
    """Detect statistical anomalies across wearable vitals & risk using Z-score and IQR."""
    if z_threshold <= 0:
        raise ValueError("z_threshold must be positive.")
    if iqr_multiplier <= 0:
        raise ValueError("iqr_multiplier must be positive.")

    total_rows = int(len(df))
    if total_rows < 3:
        return AnomalyReport(
            total_anomalies=0,
            anomalous_record_count=0,
            anomaly_rate_pct=0.0,
            anomalies_by_metric={},
            anomalies=[],
        )

    anomalies: List[WearableAnomaly] = []
    anomalous_indices = set()
    by_metric: Dict[str, int] = {}

    for metric_name, col_name in ANALYTICS_METRIC_COLUMNS.items():
        if col_name not in df.columns:
            continue
        vals = pd.to_numeric(df[col_name], errors="coerce").astype(float).to_numpy()
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=0))
        q1, q3 = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
        iqr = q3 - q1

        iqr_low = q1 - iqr_multiplier * iqr
        iqr_high = q3 + iqr_multiplier * iqr
        z_low = mean - z_threshold * std
        z_high = mean + z_threshold * std

        expected_min = round(min(iqr_low, z_low) if std > 0 else iqr_low, 4)
        expected_max = round(max(iqr_high, z_high) if std > 0 else iqr_high, 4)

        for idx, val in enumerate(vals):
            z_score = ((val - mean) / std) if std > 1e-12 else 0.0
            is_z = abs(z_score) >= z_threshold
            is_iqr = (iqr > 1e-12) and (val < iqr_low or val > iqr_high)

            if not (is_z or is_iqr):
                continue

            if is_z and is_iqr:
                method = "both"
            elif is_z:
                method = "z_score"
            else:
                method = "iqr"

            direction = "high" if val >= mean else "low"
            is_extreme_iqr = (iqr > 1e-12) and (
                val < (q1 - 2.0 * iqr_multiplier * iqr) or val > (q3 + 2.0 * iqr_multiplier * iqr)
            )
            severity = "high" if (abs(z_score) >= 3.0 or is_extreme_iqr) else "moderate"
            ts_str = timestamps.iloc[idx].isoformat() if timestamps is not None else None

            anomalies.append(
                WearableAnomaly(
                    record_index=int(idx),
                    timestamp=ts_str,
                    metric=metric_name,
                    value=round(float(val), 4),
                    z_score=round(float(z_score), 4),
                    method=method,
                    severity=severity,
                    direction=direction,
                    expected_min=expected_min,
                    expected_max=expected_max,
                )
            )
            anomalous_indices.add(idx)
            by_metric[metric_name] = by_metric.get(metric_name, 0) + 1

    anomalous_record_count = len(anomalous_indices)
    anomaly_rate = round((anomalous_record_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0

    return AnomalyReport(
        total_anomalies=len(anomalies),
        anomalous_record_count=anomalous_record_count,
        anomaly_rate_pct=anomaly_rate,
        anomalies_by_metric=by_metric,
        anomalies=anomalies,
    )


def build_wearable_analytics_report(
    raw_df: pd.DataFrame,
    batch_result: WearableBatchResult,
    rolling_windows: Sequence[int] = (3, 7),
    z_threshold: float = 2.0,
    iqr_multiplier: float = 1.5,
) -> WearableAnalyticsReport:
    """Combine completeness, ML predictions, rolling averages, trends, and anomalies."""
    completeness = compute_data_completeness(raw_df)
    enriched_df = pd.DataFrame(batch_result.records)

    timestamps, ts_source = _resolve_timestamps(enriched_df)
    # Ensure chronological ordering when timestamps are provided
    if ts_source == "provided":
        order = timestamps.argsort(kind="mergesort")
        enriched_df = enriched_df.iloc[order].reset_index(drop=True)
        timestamps = timestamps.iloc[order].reset_index(drop=True)

    rolling_averages = compute_rolling_averages(enriched_df, timestamps, windows=rolling_windows)
    daily_trends, weekly_trends, trend_directions = compute_daily_and_weekly_trends(
        enriched_df, timestamps
    )
    anomalies = detect_statistical_anomalies(
        enriched_df,
        timestamps=timestamps,
        z_threshold=z_threshold,
        iqr_multiplier=iqr_multiplier,
    )

    return WearableAnalyticsReport(
        completeness=completeness,
        batch_summary=batch_result.summary,
        rolling_averages=rolling_averages,
        daily_trends=daily_trends,
        weekly_trends=weekly_trends,
        trend_directions=trend_directions,
        timestamp_source=ts_source,
        anomalies=anomalies,
        records=enriched_df.to_dict(orient="records"),
    )
