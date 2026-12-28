"""Typed, JSON-serializable data models for Cardynex Core and Agensi skill integration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence


class MissingClinicalFeaturesError(ValueError):
    """Raised when one or more required clinical/wearable features are missing or non-finite."""

    def __init__(self, missing_features: Sequence[str], context: str = "prediction") -> None:
        self.missing_features = list(missing_features)
        joined = ", ".join(self.missing_features)
        super().__init__(
            f"Cannot perform cardiovascular {context}: missing or invalid required features: {joined}"
        )


def _is_missing_numeric(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return True
    try:
        num = float(value)
    except (TypeError, ValueError):
        return True
    return not math.isfinite(num)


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
        required_fields = (
            ("age", self.age),
            ("sex", self.sex),
            ("blood_pressure", self.blood_pressure),
            ("cholesterol", self.cholesterol),
            ("heart_rate", self.heart_rate),
            ("exang", self.exang),
            ("oldpeak", self.oldpeak),
        )
        missing = [name for name, val in required_fields if _is_missing_numeric(val)]
        if missing:
            raise MissingClinicalFeaturesError(missing, context="wearable prediction")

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
        required_keys = ("age", "sex", "trestbps", "chol", "thalach", "exang", "oldpeak")
        missing = [k for k in required_keys if k not in row or _is_missing_numeric(row[k])]
        if missing:
            raise MissingClinicalFeaturesError(missing, context="wearable prediction")
        metrics = cls(
            age=float(row["age"]),
            sex=int(row["sex"]),
            blood_pressure=float(row["trestbps"]),
            cholesterol=float(row["chol"]),
            heart_rate=float(row["thalach"]),
            exang=int(row["exang"]),
            oldpeak=float(row["oldpeak"]),
        )
        metrics.validate()
        return metrics


@dataclass(frozen=True)
class ClinicalPatientMetrics(SerializableMixin):
    """Full 13-feature clinical input metrics for the Soft-Voting Ensemble model."""

    age: float
    sex: int  # 0 = Female, 1 = Male
    cp: int  # Chest pain type (1..4)
    blood_pressure: float  # Resting blood pressure (trestbps, mmHg)
    cholesterol: float  # Serum cholesterol (chol, mg/dL)
    fbs: int  # Fasting blood sugar > 120 mg/dL (0/1)
    restecg: int  # Resting ECG results (0..2)
    heart_rate: float  # Max heart rate achieved (thalach, bpm)
    exang: int  # Exercise-induced angina (0/1)
    oldpeak: float  # ST depression induced by exercise
    slope: int  # Peak exercise ST segment slope (1..3)
    ca: float  # Number of major vessels colored by fluoroscopy (0..3)
    thal: float  # Thalassemia test result (3, 6, 7)

    def validate(self) -> None:
        required_fields = (
            ("age", self.age),
            ("sex", self.sex),
            ("cp", self.cp),
            ("blood_pressure", self.blood_pressure),
            ("cholesterol", self.cholesterol),
            ("fbs", self.fbs),
            ("restecg", self.restecg),
            ("heart_rate", self.heart_rate),
            ("exang", self.exang),
            ("oldpeak", self.oldpeak),
            ("slope", self.slope),
            ("ca", self.ca),
            ("thal", self.thal),
        )
        missing = [name for name, val in required_fields if _is_missing_numeric(val)]
        if missing:
            raise MissingClinicalFeaturesError(missing, context="clinical prediction")

        self.to_wearable_metrics().validate()
        if self.cp not in (1, 2, 3, 4):
            raise ValueError(f"cp must be in {{1, 2, 3, 4}}, got {self.cp}")
        if self.fbs not in (0, 1):
            raise ValueError(f"fbs must be 0 or 1, got {self.fbs}")
        if self.restecg not in (0, 1, 2):
            raise ValueError(f"restecg must be in {{0, 1, 2}}, got {self.restecg}")
        if self.slope not in (1, 2, 3):
            raise ValueError(f"slope must be in {{1, 2, 3}}, got {self.slope}")
        if self.ca not in (0, 1, 2, 3):
            raise ValueError(f"ca must be in {{0, 1, 2, 3}}, got {self.ca}")
        if self.thal not in (3, 6, 7):
            raise ValueError(f"thal must be in {{3, 6, 7}}, got {self.thal}")

    @classmethod
    def from_clinical_dict(cls, row: Dict[str, Any]) -> "ClinicalPatientMetrics":
        """Construct from a 13-feature clinical dict, rejecting any missing or NaN fields."""
        key_aliases = {
            "age": ("age",),
            "sex": ("sex",),
            "cp": ("cp",),
            "blood_pressure": ("blood_pressure", "trestbps"),
            "cholesterol": ("cholesterol", "chol"),
            "fbs": ("fbs",),
            "restecg": ("restecg",),
            "heart_rate": ("heart_rate", "thalach"),
            "exang": ("exang",),
            "oldpeak": ("oldpeak",),
            "slope": ("slope",),
            "ca": ("ca",),
            "thal": ("thal",),
        }
        resolved: Dict[str, Any] = {}
        missing: List[str] = []
        for field_name, candidates in key_aliases.items():
            val = None
            found = False
            for k in candidates:
                if k in row:
                    val = row[k]
                    found = True
                    break
            if not found or _is_missing_numeric(val):
                missing.append(field_name)
            else:
                resolved[field_name] = val

        if missing:
            raise MissingClinicalFeaturesError(missing, context="clinical prediction")

        metrics = cls(
            age=float(resolved["age"]),
            sex=int(resolved["sex"]),
            cp=int(resolved["cp"]),
            blood_pressure=float(resolved["blood_pressure"]),
            cholesterol=float(resolved["cholesterol"]),
            fbs=int(resolved["fbs"]),
            restecg=int(resolved["restecg"]),
            heart_rate=float(resolved["heart_rate"]),
            exang=int(resolved["exang"]),
            oldpeak=float(resolved["oldpeak"]),
            slope=int(resolved["slope"]),
            ca=float(resolved["ca"]),
            thal=float(resolved["thal"]),
        )
        metrics.validate()
        return metrics

    def to_wearable_metrics(self) -> PatientMetrics:
        return PatientMetrics(
            age=self.age,
            sex=self.sex,
            blood_pressure=self.blood_pressure,
            cholesterol=self.cholesterol,
            heart_rate=self.heart_rate,
            exang=self.exang,
            oldpeak=self.oldpeak,
        )

    def to_clinical_dict(self) -> Dict[str, float]:
        """Return dict keyed by canonical CLINICAL_FEATURE_COLUMNS."""
        return {
            "age": float(self.age),
            "sex": float(self.sex),
            "cp": float(self.cp),
            "trestbps": float(self.blood_pressure),
            "chol": float(self.cholesterol),
            "fbs": float(self.fbs),
            "restecg": float(self.restecg),
            "thalach": float(self.heart_rate),
            "exang": float(self.exang),
            "oldpeak": float(self.oldpeak),
            "slope": float(self.slope),
            "ca": float(self.ca),
            "thal": float(self.thal),
        }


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


@dataclass(frozen=True)
class FeatureContribution(SerializableMixin):
    """Individual SHAP contribution for a single input feature."""

    feature: str
    display_name: str
    value: float
    shap_value: float
    abs_shap_value: float
    direction: str  # "increases_risk", "decreases_risk", or "neutral"
    contribution_pct: float


@dataclass(frozen=True)
class WaterfallStep(SerializableMixin):
    """Single step in a cumulative SHAP waterfall breakdown."""

    feature: str
    display_name: str
    feature_value: float
    shap_value: float
    cumulative_start: float
    cumulative_end: float
    direction: str


@dataclass(frozen=True)
class WaterfallPlotData(SerializableMixin):
    """Frontend-independent waterfall plot specification with optional rendered image."""

    base_value: float
    final_value: float
    steps: List[WaterfallStep]
    image_base64: Optional[str] = None
    image_format: Optional[str] = None
    image_path: Optional[str] = None


@dataclass(frozen=True)
class IndividualExplanation(SerializableMixin):
    """Complete SHAP explainability breakdown for one patient prediction."""

    metrics: PatientMetrics
    base_value: float
    predicted_probability: float
    shap_sum: float
    contributions: List[FeatureContribution]
    top_risk_factors: List[FeatureContribution]
    top_protective_factors: List[FeatureContribution]
    waterfall: WaterfallPlotData
    summary_text: str


@dataclass(frozen=True)
class FeatureImportanceRank(SerializableMixin):
    """Global SHAP importance ranking for a single feature."""

    rank: int
    feature: str
    display_name: str
    mean_abs_shap: float
    mean_shap: float
    importance_pct: float


@dataclass(frozen=True)
class GlobalShapReport(SerializableMixin):
    """Global SHAP feature importance rankings across a dataset or wearable batch."""

    sample_count: int
    base_value: float
    importance_rankings: List[FeatureImportanceRank]


@dataclass(frozen=True)
class DataCompletenessReport(SerializableMixin):
    """Data quality and completeness metrics for a wearable dataset."""

    total_rows: int
    valid_rows: int
    incomplete_rows: int
    overall_score: float
    row_completeness_rate: float
    column_scores: Dict[str, float]
    missing_counts: Dict[str, int]
    has_timestamps: bool
    timestamp_completeness: float
    quality_grade: str


@dataclass(frozen=True)
class RollingAverageSeries(SerializableMixin):
    """Rolling average series for a single wearable metric and window size."""

    metric: str
    window: int
    timestamps: List[str]
    values: List[float]
    latest_value: float
    min_value: float
    max_value: float


@dataclass(frozen=True)
class TrendBucket(SerializableMixin):
    """Aggregated daily or weekly cardiovascular wearable trend bucket."""

    period: str
    record_count: int
    avg_heart_rate: float
    max_heart_rate: float
    min_heart_rate: float
    avg_blood_pressure: float
    avg_cholesterol: float
    avg_risk_probability: float
    max_risk_probability: float
    critical_events_count: int


@dataclass(frozen=True)
class WearableAnomaly(SerializableMixin):
    """Single statistically detected anomaly in wearable telemetry."""

    record_index: int
    timestamp: Optional[str]
    metric: str
    value: float
    z_score: float
    method: str  # "z_score", "iqr", or "both"
    severity: str  # "moderate" or "high"
    direction: str  # "high" or "low"
    expected_min: float
    expected_max: float


@dataclass(frozen=True)
class AnomalyReport(SerializableMixin):
    """Summary of statistical anomalies across wearable records."""

    total_anomalies: int
    anomalous_record_count: int
    anomaly_rate_pct: float
    anomalies_by_metric: Dict[str, int]
    anomalies: List[WearableAnomaly]


@dataclass(frozen=True)
class WearableAnalyticsReport(SerializableMixin):
    """Comprehensive frontend-independent wearable analytics report."""

    completeness: DataCompletenessReport
    batch_summary: WearableBatchSummary
    rolling_averages: List[RollingAverageSeries]
    daily_trends: List[TrendBucket]
    weekly_trends: List[TrendBucket]
    trend_directions: Dict[str, str]
    timestamp_source: str  # "provided" or "inferred"
    anomalies: AnomalyReport
    records: List[Dict[str, Any]]


@dataclass(frozen=True)
class FoldMetrics(SerializableMixin):
    """Metrics for a single cross-validation fold."""

    fold: int
    accuracy: float
    sensitivity: float  # Recall / TPR
    specificity: float  # TNR
    f1: float
    roc_auc: float
    brier_score: float
    confusion_matrix: List[List[int]]
    decision_threshold: float = 0.5


@dataclass(frozen=True)
class CalibrationCurveData(SerializableMixin):
    """Frontend-independent calibration curve coordinates and ECE."""

    model_name: str
    brier_score: float
    expected_calibration_error: float
    n_bins: int
    strategy: str
    mean_predicted_value: List[float]
    fraction_of_positives: List[float]
    bin_counts: List[int]
    image_base64: Optional[str] = None
    image_format: Optional[str] = None
    image_path: Optional[str] = None


@dataclass(frozen=True)
class CrossValidationSummary(SerializableMixin):
    """Aggregated Stratified K-Fold CV metrics, ROC curve, and calibration for one model."""

    model_name: str
    n_splits: int
    mean_accuracy: float
    std_accuracy: float
    mean_sensitivity: float
    std_sensitivity: float
    mean_specificity: float
    std_specificity: float
    mean_f1: float
    std_f1: float
    mean_roc_auc: float
    std_roc_auc: float
    mean_brier_score: float
    std_brier_score: float
    oof_sensitivity: float
    oof_specificity: float
    oof_roc_auc: float
    oof_brier_score: float
    roc_curve: Dict[str, Any]
    calibration: CalibrationCurveData
    folds: List[FoldMetrics]
    mean_decision_threshold: float = 0.5


@dataclass(frozen=True)
class LeakageCheckItem(SerializableMixin):
    """Outcome of a single automated data leakage check."""

    check_name: str
    passed: bool
    severity: str  # "info", "warning", "critical"
    details: str
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DataLeakageReport(SerializableMixin):
    """Aggregate report of all automated data leakage checks."""

    overall_passed: bool
    checks_passed: int
    checks_failed: int
    checks: List[LeakageCheckItem]


@dataclass(frozen=True)
class ModelValidationReport(SerializableMixin):
    """Complete clinical validation report: CV, sensitivity/specificity, ROC-AUC, Brier, calibration, leakage."""

    dataset_rows: int
    n_splits: int
    models: List[CrossValidationSummary]
    leakage_report: DataLeakageReport
    recommended_model: str
    feature_set: str = "clinical"
    include_engineered_features: bool = True
    tune_threshold: bool = True


@dataclass(frozen=True)
class PdfReportResult(SerializableMixin):
    """Metadata and downloadable payload for a generated ReportLab PDF report."""

    generated_at: str
    size_bytes: int
    sections_included: List[str]
    file_path: Optional[str] = None
    pdf_base64: Optional[str] = None


@dataclass(frozen=True)
class CalibrationBenchmarkEntry(SerializableMixin):
    """Nested Stratified CV evaluation for one model + calibration configuration."""

    mode: str  # "wearable" or "clinical"
    base_model: str
    calibration_method: str  # "uncalibrated", "platt_sigmoid", or "isotonic"
    config_name: str
    outer_splits: int
    inner_splits: int
    mean_accuracy: float
    std_accuracy: float
    mean_sensitivity: float
    std_sensitivity: float
    mean_specificity: float
    std_specificity: float
    mean_roc_auc: float
    std_roc_auc: float
    mean_brier_score: float
    std_brier_score: float
    oof_accuracy: float
    oof_sensitivity: float
    oof_specificity: float
    oof_roc_auc: float
    oof_brier_score: float
    ece: float
    calibration_curve: CalibrationCurveData
    folds: List[FoldMetrics]


@dataclass(frozen=True)
class CalibrationComparisonReport(SerializableMixin):
    """Comparative Nested Stratified CV report across all 6 uncalibrated/Platt/Isotonic configurations."""

    total_dataset_rows: int
    dev_rows_used: int
    holdout_rows_untouched: int
    outer_splits: int
    inner_splits: int
    n_bins: int
    entries: List[CalibrationBenchmarkEntry]
    recommended_wearable: str
    recommended_clinical: str
    wearable_plot: Optional[Dict[str, Any]] = None
    clinical_plot: Optional[Dict[str, Any]] = None
