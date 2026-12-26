"""Typed, JSON-serializable data models for Cardynex Core and Agensi skill integration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class SerializableMixin:
    """Mixin providing clean dictionary conversion for JSON/agent tool serialization."""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PatientMetrics(SerializableMixin):
    """Input cardiovascular metrics for a single patient or wearable reading."""

    age: float
    sex: int  # 0 = Female, 1 = Male
    blood_pressure: float  # Resting blood pressure (trestbps, mmHg)
    cholesterol: float  # Serum cholesterol (chol, mg/dL)
    heart_rate: float  # Max/current heart rate (thalach, bpm)
    exang: int  # Exercise-induced angina (0 = No, 1 = Yes)
    oldpeak: float  # ST depression induced by exercise

    def validate(self) -> None:
        if self.age <= 0 or self.age > 130:
            raise ValueError(f"age must be in (0, 130], got {self.age}")
        if self.sex not in (0, 1):
            raise ValueError(f"sex must be 0 (Female) or 1 (Male), got {self.sex}")
        if self.blood_pressure <= 0:
            raise ValueError(f"blood_pressure must be positive, got {self.blood_pressure}")
        if self.cholesterol <= 0:
            raise ValueError(f"cholesterol must be positive, got {self.cholesterol}")
        if self.heart_rate <= 0:
            raise ValueError(f"heart_rate must be positive, got {self.heart_rate}")
        if self.exang not in (0, 1):
            raise ValueError(f"exang must be 0 (No) or 1 (Yes), got {self.exang}")
        if self.oldpeak < 0:
            raise ValueError(f"oldpeak must be non-negative, got {self.oldpeak}")

    def to_feature_list(self) -> List[float]:
        """Return feature values ordered to match HAZARD_FEATURE_COLUMNS."""
        return [
            float(self.age),
            int(self.sex),
            float(self.blood_pressure),
            float(self.cholesterol),
            float(self.heart_rate),
            int(self.exang),
            float(self.oldpeak),
        ]

    @classmethod
    def from_cleveland_dict(cls, row: Dict[str, Any]) -> "PatientMetrics":
        """Construct from Cleveland/wearable column names (trestbps, chol, thalach)."""
        return cls(
            age=float(row["age"]),
            sex=int(row["sex"]),
            blood_pressure=float(row["trestbps"]),
            cholesterol=float(row["chol"]),
            heart_rate=float(row["thalach"]),
            exang=int(row["exang"]),
            oldpeak=float(row["oldpeak"]),
        )


@dataclass(frozen=True)
class AlertTrigger(SerializableMixin):
    """Represents a triggered alert evaluation before or after persistence."""

    severity: str  # "Critical" or "High"
    message: str


@dataclass(frozen=True)
class RiskAssessment(SerializableMixin):
    """Complete cardiovascular risk & decision assessment for a single reading."""

    metrics: PatientMetrics
    risk_probability: float
    risk_level: str  # "Low Risk", "Moderate Risk", "High Risk"
    health_status: str  # "Stable", "Moderate", "High", "Critical"
    decision_code: int
    recommendation: str
    monitoring_insight: str
    alert: Optional[AlertTrigger] = None
    timestamp: Optional[str] = None


@dataclass(frozen=True)
class WearableBatchSummary(SerializableMixin):
    """Aggregate summary for a batch wearable CSV analysis."""

    total_records: int
    dropped_rows: int
    average_risk: float
    max_risk: float
    min_risk: float
    critical_events_count: int
    recommendation_distribution: Dict[str, int]
    risk_level_distribution: Dict[str, int]


@dataclass(frozen=True)
class WearableBatchResult(SerializableMixin):
    """Full output from batch wearable CSV analysis."""

    summary: WearableBatchSummary
    records: List[Dict[str, Any]]
    critical_events: List[Dict[str, Any]]
    trends: Dict[str, List[float]]


@dataclass(frozen=True)
class HealthRecord(SerializableMixin):
    """Persisted patient health checkup / monitoring record."""

    username: str
    timestamp: str
    heart_rate: float
    blood_pressure: float
    cholesterol: float
    risk_probability: float
    recommendation: str
    id: Optional[int] = None


@dataclass(frozen=True)
class AlertRecord(SerializableMixin):
    """Persisted cardiovascular alert."""

    username: str
    timestamp: str
    severity: str
    message: str
    id: Optional[int] = None


@dataclass(frozen=True)
class HealthReport(SerializableMixin):
    """Frontend-independent healthcare analytics report for a user."""

    username: str
    total_records: int
    average_risk: float
    max_heart_rate: float
    average_heart_rate: float
    average_blood_pressure: float
    average_cholesterol: float
    critical_events_count: int
    latest_assessment: Optional[Dict[str, Any]]
    risk_level_distribution: Dict[str, int]
    recommendation_distribution: Dict[str, int]
    trends: Dict[str, List[Any]]
    records: List[Dict[str, Any]]


@dataclass(frozen=True)
class AlertReport(SerializableMixin):
    """Frontend-independent alert analytics report for a user."""

    username: str
    total_alerts: int
    critical_count: int
    high_count: int
    severity_distribution: Dict[str, int]
    safety_recommendation: str
    timeline: List[Dict[str, Any]]
    alerts: List[Dict[str, Any]]


@dataclass(frozen=True)
class ModelEvaluation(SerializableMixin):
    """Evaluation metrics for a trained classification model."""

    model_name: str
    accuracy: float
    recall: float
    f1: float
    false_negatives: int
    roc_auc: Optional[float] = None
    confusion_matrix: List[List[int]] = field(default_factory=list)


@dataclass(frozen=True)
class AssistantResponse(SerializableMixin):
    """Structured response from the AI health assistant engine."""

    success: bool
    reply: str
    model: str
    error: Optional[str] = None
