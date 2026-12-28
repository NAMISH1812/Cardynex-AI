"""Inference engine for single-patient checkups, live monitoring, and batch wearable data."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from cardynex_core.analytics.alerts import evaluate_alert
from cardynex_core.analytics.risk import (
    classify_health_status,
    classify_risk_level,
    generate_monitoring_insight,
)
from cardynex_core.config import (
    ALERT_CRITICAL_THRESHOLD,
    CLINICAL_FEATURE_COLUMNS,
    DECISION_MAP,
    HAZARD_FEATURE_COLUMNS,
)
from cardynex_core.data.wearable import (
    clean_wearable_dataframe,
    generate_simulated_metrics,
    normalize_wearable_columns,
)
from cardynex_core.ml.models import ModelRegistry
from cardynex_core.schemas import (
    ClinicalPatientMetrics,
    MissingClinicalFeaturesError,
    PatientMetrics,
    RiskAssessment,
    WearableBatchResult,
    WearableBatchSummary,
)


def _assert_complete_numeric_matrix(
    X: np.ndarray,
    feature_names: tuple,
    context: str,
) -> None:
    """Defense-in-depth guard ensuring no NaN or non-finite feature values reach predict_proba."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        raise MissingClinicalFeaturesError(list(feature_names), context=context)
    bad_cols = [
        feature_names[idx]
        for idx in range(min(arr.shape[1], len(feature_names)))
        if not np.all(np.isfinite(arr[:, idx]))
    ]
    if bad_cols:
        raise MissingClinicalFeaturesError(bad_cols, context=context)


class CardiovascularPredictor:
    """Stateless, frontend-independent inference engine backed by a ModelRegistry."""

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self.registry = registry or ModelRegistry()

    def predict(self, metrics: PatientMetrics) -> RiskAssessment:
        """Run cardiovascular hazard + decision intelligence inference for one patient."""
        metrics.validate()
        feature_array = np.array([metrics.to_feature_list()], dtype=float)
        _assert_complete_numeric_matrix(
            feature_array, HAZARD_FEATURE_COLUMNS, context="wearable prediction"
        )

        risk_probability = float(
            self.registry.hazard_model.predict_proba(feature_array)[0][1]
        )

        decision_input = pd.DataFrame(
            {
                "heart_rate": [metrics.heart_rate],
                "blood_pressure": [metrics.blood_pressure],
                "cholesterol": [metrics.cholesterol],
                "risk_probability": [risk_probability],
            }
        )

        decision_code = int(self.registry.decision_model.predict(decision_input)[0])
        recommendation = DECISION_MAP.get(decision_code, "Continue Monitoring")
        risk_level = classify_risk_level(risk_probability)
        health_status = classify_health_status(risk_probability)
        insight = generate_monitoring_insight(risk_probability)
        alert = evaluate_alert(risk_probability)

        return RiskAssessment(
            metrics=metrics,
            risk_probability=round(risk_probability, 4),
            risk_level=risk_level,
            health_status=health_status,
            decision_code=decision_code,
            recommendation=recommendation,
            monitoring_insight=insight,
            alert=alert,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def predict_clinical(self, metrics: ClinicalPatientMetrics) -> RiskAssessment:
        """Run full 13-feature clinical Soft-Voting Ensemble + decision inference."""
        metrics.validate()
        clinical_df = pd.DataFrame([metrics.to_clinical_dict()])
        _assert_complete_numeric_matrix(
            clinical_df[list(CLINICAL_FEATURE_COLUMNS)].to_numpy(dtype=float),
            CLINICAL_FEATURE_COLUMNS,
            context="clinical prediction",
        )
        risk_probability = float(
            self.registry.clinical_model.predict_proba(clinical_df)[0][1]
        )

        decision_input = pd.DataFrame(
            {
                "heart_rate": [metrics.heart_rate],
                "blood_pressure": [metrics.blood_pressure],
                "cholesterol": [metrics.cholesterol],
                "risk_probability": [risk_probability],
            }
        )

        decision_code = int(self.registry.decision_model.predict(decision_input)[0])
        recommendation = DECISION_MAP.get(decision_code, "Continue Monitoring")
        risk_level = classify_risk_level(risk_probability)
        health_status = classify_health_status(risk_probability)
        insight = generate_monitoring_insight(risk_probability)
        alert = evaluate_alert(risk_probability)

        return RiskAssessment(
            metrics=metrics.to_wearable_metrics(),
            risk_probability=round(risk_probability, 4),
            risk_level=risk_level,
            health_status=health_status,
            decision_code=decision_code,
            recommendation=recommendation,
            monitoring_insight=insight,
            alert=alert,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def predict_live_simulation(self, seed: Optional[int] = None) -> RiskAssessment:
        """Generate a simulated wearable reading and run full risk & decision inference."""
        import random

        rng = random.Random(seed) if seed is not None else None
        metrics = generate_simulated_metrics(rng=rng)
        return self.predict(metrics)

    def predict_wearable_batch(
        self,
        raw_df: pd.DataFrame,
        strict: bool = False,
    ) -> WearableBatchResult:
        """Clean and run batch risk + decision inference on wearable DataFrame."""
        df, dropped_rows = clean_wearable_dataframe(raw_df, strict=strict)
        required = list(HAZARD_FEATURE_COLUMNS)

        X_array = df[required].to_numpy(dtype=float)
        _assert_complete_numeric_matrix(
            X_array, HAZARD_FEATURE_COLUMNS, context="wearable batch prediction"
        )
        risk_probabilities = self.registry.hazard_model.predict_proba(X_array)[:, 1]
        df["risk_probability"] = np.round(risk_probabilities, 4)

        decision_features = pd.DataFrame(
            {
                "heart_rate": df["thalach"].astype(float),
                "blood_pressure": df["trestbps"].astype(float),
                "cholesterol": df["chol"].astype(float),
                "risk_probability": risk_probabilities,
            }
        )
        decision_codes = self.registry.decision_model.predict(decision_features)
        df["decision_code"] = [int(c) for c in decision_codes]
        df["recommendation"] = [
            DECISION_MAP.get(int(c), "Continue Monitoring") for c in decision_codes
        ]
        df["risk_level"] = [classify_risk_level(float(r)) for r in risk_probabilities]

        critical_df = df[df["risk_probability"] > ALERT_CRITICAL_THRESHOLD]

        summary = WearableBatchSummary(
            total_records=int(len(df)),
            dropped_rows=int(dropped_rows),
            average_risk=round(float(df["risk_probability"].mean()), 4),
            max_risk=round(float(df["risk_probability"].max()), 4),
            min_risk=round(float(df["risk_probability"].min()), 4),
            critical_events_count=int(len(critical_df)),
            recommendation_distribution={
                str(k): int(v) for k, v in df["recommendation"].value_counts().items()
            },
            risk_level_distribution={
                str(k): int(v) for k, v in df["risk_level"].value_counts().items()
            },
        )

        trends: Dict[str, List[float]] = {
            "risk_probability": [float(v) for v in df["risk_probability"].tolist()],
            "heart_rate": [float(v) for v in df["thalach"].tolist()],
            "blood_pressure": [float(v) for v in df["trestbps"].tolist()],
            "cholesterol": [float(v) for v in df["chol"].tolist()],
        }

        return WearableBatchResult(
            summary=summary,
            records=df.to_dict(orient="records"),
            critical_events=critical_df.to_dict(orient="records"),
            trends=trends,
        )

    def predict_clinical_batch(
        self,
        raw_df: pd.DataFrame,
        strict: bool = True,
    ) -> WearableBatchResult:
        """Validate all 13 clinical features and run batch Clinical Soft-Voting Ensemble inference.

        By default (`strict=True`), prevents prediction if ANY required clinical column
        is missing or if ANY row has a missing/NaN/non-finite clinical feature.
        """
        df = normalize_wearable_columns(raw_df)
        required = list(CLINICAL_FEATURE_COLUMNS)
        missing_cols = [col for col in required if col not in df.columns]
        if missing_cols:
            raise MissingClinicalFeaturesError(missing_cols, context="clinical batch prediction")

        initial_count = len(df)
        missing_value_cols: List[str] = []
        for col in required:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df.loc[~np.isfinite(df[col]), col] = np.nan
            if df[col].isna().any():
                missing_value_cols.append(col)

        if strict and missing_value_cols:
            raise MissingClinicalFeaturesError(
                missing_value_cols, context="clinical batch prediction"
            )

        df = df.dropna(subset=required).reset_index(drop=True)
        dropped_rows = initial_count - len(df)
        if len(df) == 0:
            raise MissingClinicalFeaturesError(
                missing_value_cols or required,
                context="clinical batch prediction (no valid rows remaining)",
            )

        X_df = df[required]
        _assert_complete_numeric_matrix(
            X_df.to_numpy(dtype=float),
            CLINICAL_FEATURE_COLUMNS,
            context="clinical batch prediction",
        )
        risk_probabilities = self.registry.clinical_model.predict_proba(X_df)[:, 1]
        df["risk_probability"] = np.round(risk_probabilities, 4)

        decision_features = pd.DataFrame(
            {
                "heart_rate": df["thalach"].astype(float),
                "blood_pressure": df["trestbps"].astype(float),
                "cholesterol": df["chol"].astype(float),
                "risk_probability": risk_probabilities,
            }
        )
        decision_codes = self.registry.decision_model.predict(decision_features)
        df["decision_code"] = [int(c) for c in decision_codes]
        df["recommendation"] = [
            DECISION_MAP.get(int(c), "Continue Monitoring") for c in decision_codes
        ]
        df["risk_level"] = [classify_risk_level(float(r)) for r in risk_probabilities]

        critical_df = df[df["risk_probability"] > ALERT_CRITICAL_THRESHOLD]
        summary = WearableBatchSummary(
            total_records=int(len(df)),
            dropped_rows=int(dropped_rows),
            average_risk=round(float(df["risk_probability"].mean()), 4),
            max_risk=round(float(df["risk_probability"].max()), 4),
            min_risk=round(float(df["risk_probability"].min()), 4),
            critical_events_count=int(len(critical_df)),
            recommendation_distribution={
                str(k): int(v) for k, v in df["recommendation"].value_counts().items()
            },
            risk_level_distribution={
                str(k): int(v) for k, v in df["risk_level"].value_counts().items()
            },
        )
        trends: Dict[str, List[float]] = {
            "risk_probability": [float(v) for v in df["risk_probability"].tolist()],
            "heart_rate": [float(v) for v in df["thalach"].tolist()],
            "blood_pressure": [float(v) for v in df["trestbps"].tolist()],
            "cholesterol": [float(v) for v in df["chol"].tolist()],
        }
        return WearableBatchResult(
            summary=summary,
            records=df.to_dict(orient="records"),
            critical_events=critical_df.to_dict(orient="records"),
            trends=trends,
        )
