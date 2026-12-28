"""High-level CardynexService facade designed for Agensi AI agent skill integration."""

from __future__ import annotations

import inspect
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from cardynex_core.analytics.alerts import (
    build_alert_report,
    evaluate_alert,
    export_alert_report_csv,
)
from cardynex_core.analytics.pdf_reports import generate_cardiovascular_pdf_report
from cardynex_core.analytics.reporting import (
    build_health_report,
    export_health_report_csv,
    export_health_report_json,
    export_health_report_markdown,
)
from cardynex_core.analytics.risk import (
    classify_health_status,
    classify_risk_level,
    generate_monitoring_insight,
)
from cardynex_core.analytics.wearable import (
    build_wearable_analytics_report,
    compute_data_completeness,
)
from cardynex_core.assistant.engine import (
    QUICK_QUESTIONS,
    HealthAssistantEngine,
    context_from_assessment,
    context_from_health_record,
)
from cardynex_core.config import (
    DEFAULT_ALLOW_EXTERNAL_API,
    DEFAULT_CLINICAL_MODEL_PATH,
    DEFAULT_COMBINED_DATASET_PATH,
    DEFAULT_DATASET_DIR,
    DEFAULT_DATASET_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_DECISION_MODEL_PATH,
    DEFAULT_HAZARD_MODEL_PATH,
)
from cardynex_core.data.preprocessing import (
    build_combined_uci_dataset,
    load_cleveland_dataset,
    preprocess_dataset,
)
from cardynex_core.data.wearable import (
    load_raw_wearable_data,
    load_wearable_csv,
    load_wearable_json,
)
from cardynex_core.ml.explainability import ShapExplainer
from cardynex_core.ml.inference import CardiovascularPredictor
from cardynex_core.ml.models import ModelRegistry

try:
    from cardynex_core.ml.calibration import run_calibration_comparison
except ImportError:  # pragma: no cover
    run_calibration_comparison = None  # type: ignore[assignment]

try:
    from cardynex_core.ml.training import TrainingPipelineResult, run_training_pipeline
except ImportError:  # pragma: no cover
    TrainingPipelineResult = Any  # type: ignore[assignment,misc]
    run_training_pipeline = None  # type: ignore[assignment]

try:
    from cardynex_core.ml.validation import (
        render_calibration_plot as _render_calibration_plot,
        run_data_leakage_checks,
        run_model_validation_suite,
    )
except ImportError:  # pragma: no cover
    _render_calibration_plot = None  # type: ignore[assignment]
    run_data_leakage_checks = None  # type: ignore[assignment]
    run_model_validation_suite = None  # type: ignore[assignment]
from cardynex_core.privacy import (
    PrivacyConfig,
    configure_privacy_logging,
    redact_text,
    sanitize_payload,
)
from cardynex_core.schemas import (
    AlertRecord,
    AlertReport,
    AssistantResponse,
    CalibrationComparisonReport,
    ClinicalPatientMetrics,
    DataCompletenessReport,
    DataLeakageReport,
    FeatureContribution,
    GlobalShapReport,
    HealthRecord,
    HealthReport,
    IndividualExplanation,
    ModelValidationReport,
    PatientMetrics,
    PdfReportResult,
    RiskAssessment,
    WaterfallPlotData,
    WearableAnalyticsReport,
    WearableBatchResult,
)
from cardynex_core.storage.repository import HealthRepository, append_health_record_csv

try:
    from cardynex_core.storage.auth import UserAuthService
except ImportError:  # pragma: no cover
    UserAuthService = None  # type: ignore[assignment]


class CardynexService:
    """Unified, frontend-independent service facade for Cardynex AI capabilities.

    Every method accepts plain Python primitives / typed dataclasses and returns
    JSON-serializable dataclasses, making it directly wrappable as Agensi AI
    agent skill tools or MCP endpoints.
    """

    def __init__(
        self,
        hazard_model_path: Union[str, Path] = DEFAULT_HAZARD_MODEL_PATH,
        clinical_model_path: Union[str, Path] = DEFAULT_CLINICAL_MODEL_PATH,
        decision_model_path: Union[str, Path] = DEFAULT_DECISION_MODEL_PATH,
        db_path: Union[str, Path] = DEFAULT_DB_PATH,
        allow_external_api: bool = DEFAULT_ALLOW_EXTERNAL_API,
        assistant_engine: Optional[HealthAssistantEngine] = None,
        repository: Optional[HealthRepository] = None,
        registry: Optional[ModelRegistry] = None,
    ) -> None:
        configure_privacy_logging("cardynex_core")
        self.registry = registry or ModelRegistry(
            hazard_model_path=hazard_model_path,
            clinical_model_path=clinical_model_path,
            decision_model_path=decision_model_path,
        )
        self.predictor = CardiovascularPredictor(registry=self.registry)
        self.explainer = ShapExplainer(registry=self.registry)
        self.repository = repository or HealthRepository(db_path=db_path)
        self.auth = UserAuthService(repository=self.repository) if UserAuthService is not None else None
        self.assistant = assistant_engine or HealthAssistantEngine(
            allow_external_api=allow_external_api
        )
        self.privacy_config = PrivacyConfig(
            in_memory_only=self.repository.is_in_memory,
            allow_external_api=self.assistant.allow_external_api,
            redact_logs=True,
        )

    def get_privacy_status(self) -> Dict[str, Any]:
        """Return active privacy controls (in-memory processing, external API gate, log redaction)."""
        return self.privacy_config.to_dict()

    def close(self) -> None:
        self.repository.close()

    def __enter__(self) -> "CardynexService":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # -----------------------------
    # Tool 1: Single-Patient Risk Assessment
    # -----------------------------

    def assess_patient(
        self,
        age: float,
        sex: int,
        blood_pressure: float,
        cholesterol: float,
        heart_rate: float,
        exang: int,
        oldpeak: float,
        username: Optional[str] = None,
        persist: bool = False,
    ) -> RiskAssessment:
        """Predict cardiovascular risk and clinical recommendation for a patient.

        When `persist=True` and `username` is provided, saves the health record
        and any triggered High/Critical alert to the repository.
        """
        metrics = PatientMetrics(
            age=age,
            sex=sex,
            blood_pressure=blood_pressure,
            cholesterol=cholesterol,
            heart_rate=heart_rate,
            exang=exang,
            oldpeak=oldpeak,
        )
        assessment = self.predictor.predict(metrics)

        if persist and username:
            self.repository.save_health_record(
                username=username,
                heart_rate=metrics.heart_rate,
                blood_pressure=metrics.blood_pressure,
                cholesterol=metrics.cholesterol,
                risk_probability=assessment.risk_probability,
                recommendation=assessment.recommendation,
                timestamp=assessment.timestamp,
            )
            if assessment.alert is not None:
                self.repository.create_alert(
                    username=username,
                    severity=assessment.alert.severity,
                    message=assessment.alert.message,
                    timestamp=assessment.timestamp,
                )

        return assessment

    def assess_clinical_patient(
        self,
        age: float,
        sex: int,
        cp: int,
        blood_pressure: float,
        cholesterol: float,
        fbs: int,
        restecg: int,
        heart_rate: float,
        exang: int,
        oldpeak: float,
        slope: int,
        ca: float,
        thal: float,
        username: Optional[str] = None,
        persist: bool = False,
    ) -> RiskAssessment:
        """Predict cardiovascular risk using the Full Clinical-Mode Soft-Voting Ensemble (13 features)."""
        metrics = ClinicalPatientMetrics(
            age=age,
            sex=sex,
            cp=cp,
            blood_pressure=blood_pressure,
            cholesterol=cholesterol,
            fbs=fbs,
            restecg=restecg,
            heart_rate=heart_rate,
            exang=exang,
            oldpeak=oldpeak,
            slope=slope,
            ca=ca,
            thal=thal,
        )
        assessment = self.predictor.predict_clinical(metrics)

        if persist and username:
            self.repository.save_health_record(
                username=username,
                heart_rate=metrics.heart_rate,
                blood_pressure=metrics.blood_pressure,
                cholesterol=metrics.cholesterol,
                risk_probability=assessment.risk_probability,
                recommendation=assessment.recommendation,
                timestamp=assessment.timestamp,
            )
            if assessment.alert is not None:
                self.repository.create_alert(
                    username=username,
                    severity=assessment.alert.severity,
                    message=assessment.alert.message,
                    timestamp=assessment.timestamp,
                )

        return assessment

    # -----------------------------
    # Tool 2: Simulated Live Monitoring
    # -----------------------------

    def simulate_live_monitoring(
        self,
        count: int = 1,
        seed: Optional[int] = None,
    ) -> List[RiskAssessment]:
        """Generate one or more simulated wearable readings with risk & decision predictions."""
        import random

        rng = random.Random(seed) if seed is not None else None
        results: List[RiskAssessment] = []
        for _ in range(count):
            sub_seed = rng.randint(0, 10**9) if rng is not None else None
            results.append(self.predictor.predict_live_simulation(seed=sub_seed))
        return results

    # -----------------------------
    # Tool 3: Batch Wearable CSV Analysis
    # -----------------------------

    def analyze_wearable_csv(
        self,
        source: Union[str, Path, io.IOBase],
        is_csv_content: bool = False,
        strict: bool = False,
    ) -> WearableBatchResult:
        """Clean and analyze a wearable CSV file or raw CSV payload."""
        raw_df = load_raw_wearable_data(
            source, input_format="csv", is_raw_content=is_csv_content
        )
        return self.predictor.predict_wearable_batch(raw_df, strict=strict)

    def analyze_wearable_json(
        self,
        source: Union[str, Path, io.IOBase, Dict[str, Any], List[Dict[str, Any]]],
        is_json_content: bool = False,
        strict: bool = False,
    ) -> WearableBatchResult:
        """Clean and analyze wearable telemetry from a JSON file, JSON string, or Python list/dict."""
        raw_df = load_raw_wearable_data(
            source, input_format="json", is_raw_content=is_json_content
        )
        return self.predictor.predict_wearable_batch(raw_df, strict=strict)

    def analyze_clinical_batch(
        self,
        source: Union[str, Path, io.IOBase, Any],
        input_format: str = "auto",
        is_raw_content: bool = False,
        strict: bool = True,
    ) -> WearableBatchResult:
        """Validate all 13 clinical features and run batch Clinical Soft-Voting Ensemble predictions."""
        raw_df = load_raw_wearable_data(
            source, input_format=input_format, is_raw_content=is_raw_content
        )
        return self.predictor.predict_clinical_batch(raw_df, strict=strict)

    def compute_wearable_analytics(
        self,
        source: Union[str, Path, io.IOBase, Any],
        input_format: str = "auto",
        is_raw_content: bool = False,
        rolling_windows: Sequence[int] = (3, 7),
        z_threshold: float = 2.0,
        iqr_multiplier: float = 1.5,
    ) -> WearableAnalyticsReport:
        """Run full wearable analytics: completeness, rolling averages, daily/weekly trends, and anomalies."""
        raw_df = load_raw_wearable_data(
            source,
            input_format=input_format,
            is_raw_content=is_raw_content,
        )
        batch_result = self.predictor.predict_wearable_batch(raw_df)
        return build_wearable_analytics_report(
            raw_df=raw_df,
            batch_result=batch_result,
            rolling_windows=rolling_windows,
            z_threshold=z_threshold,
            iqr_multiplier=iqr_multiplier,
        )

    # -----------------------------
    # Tool 4: Health Analytics & Reporting
    # -----------------------------

    def get_health_report(self, username: str) -> HealthReport:
        """Generate a structured cardiovascular health analytics report for a user."""
        records = self.repository.get_health_records(username)
        return build_health_report(username, records)

    def export_health_report(self, username: str, fmt: str = "json") -> str:
        """Export a user's health report as 'json', 'csv', or 'markdown'."""
        report = self.get_health_report(username)
        fmt_lower = fmt.lower()
        if fmt_lower == "json":
            return export_health_report_json(report)
        if fmt_lower == "csv":
            return export_health_report_csv(report)
        if fmt_lower in ("md", "markdown"):
            return export_health_report_markdown(report)
        raise ValueError(f"Unsupported export format: {fmt}. Use 'json', 'csv', or 'markdown'.")

    # -----------------------------
    # Tool 5: Alert Analytics & Reporting
    # -----------------------------

    def get_alert_report(self, username: str) -> AlertReport:
        """Generate a structured alert history & safety report for a user."""
        alerts = self.repository.get_alerts(username)
        return build_alert_report(username, alerts)

    def export_alert_report_csv(self, username: str) -> str:
        """Export a user's alert report as CSV."""
        return export_alert_report_csv(self.get_alert_report(username))

    # -----------------------------
    # Tool 6: AI Health Assistant
    # -----------------------------

    def ask_health_assistant(
        self,
        question: str,
        username: Optional[str] = None,
        assessment: Optional[RiskAssessment] = None,
    ) -> AssistantResponse:
        """Ask the AI health assistant using either an explicit assessment or the user's latest record."""
        if assessment is not None:
            context = context_from_assessment(assessment)
        elif username is not None:
            records = self.repository.get_health_records(username)
            if not records:
                return AssistantResponse(
                    success=False,
                    reply="",
                    model=self.assistant.model,
                    error=f"No health records found for user '{username}'.",
                )
            context = context_from_health_record(records[-1])
        else:
            raise ValueError("Provide either `assessment` or `username` for patient context.")

        return self.assistant.generate_response(user_data=context, user_question=question)

    # -----------------------------
    # Tool 7: ML Training & Evaluation Pipeline
    # -----------------------------

    def train_and_evaluate(
        self,
        dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
        save_artifacts: bool = False,
        include_xgboost: bool = False,
    ) -> TrainingPipelineResult:
        """Run the end-to-end model training, evaluation, and decision-model pipeline."""
        result = run_training_pipeline(
            dataset_path=dataset_path,
            save_artifacts=save_artifacts,
            hazard_model_path=self.registry.hazard_model_path,
            clinical_model_path=self.registry.clinical_model_path,
            decision_model_path=self.registry.decision_model_path,
            include_xgboost=include_xgboost,
        )
        if save_artifacts:
            self.registry.reload()
            self.explainer.reset()
        return result

    # -----------------------------
    # Tool 8: Individual SHAP Explanation & Waterfall Plot
    # -----------------------------

    def explain_patient(
        self,
        age: float,
        sex: int,
        blood_pressure: float,
        cholesterol: float,
        heart_rate: float,
        exang: int,
        oldpeak: float,
        include_waterfall_image: bool = False,
        waterfall_output_path: Optional[Union[str, Path]] = None,
        image_format: str = "png",
        max_display: int = 7,
    ) -> IndividualExplanation:
        """Explain an individual cardiovascular risk prediction with SHAP values and waterfall data."""
        metrics = PatientMetrics(
            age=age,
            sex=sex,
            blood_pressure=blood_pressure,
            cholesterol=cholesterol,
            heart_rate=heart_rate,
            exang=exang,
            oldpeak=oldpeak,
        )
        return self.explainer.explain_individual(
            metrics=metrics,
            include_waterfall_image=include_waterfall_image,
            output_path=waterfall_output_path,
            image_format=image_format,
            max_display=max_display,
        )

    def render_waterfall_plot(
        self,
        explanation: IndividualExplanation,
        output_path: Optional[Union[str, Path]] = None,
        image_format: str = "png",
        max_display: int = 7,
        return_base64: bool = True,
    ) -> WaterfallPlotData:
        """Render a headless SHAP waterfall plot image (PNG/SVG) from an IndividualExplanation."""
        return self.explainer.render_waterfall_plot(
            explanation=explanation,
            output_path=output_path,
            image_format=image_format,
            max_display=max_display,
            return_base64=return_base64,
        )

    # -----------------------------
    # Tool 9: Global SHAP Importance Rankings
    # -----------------------------

    def get_shap_importance_rankings(
        self,
        dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
        wearable_df: Optional[Any] = None,
    ) -> GlobalShapReport:
        """Compute global SHAP feature importance rankings over a wearable DataFrame or dataset."""
        if wearable_df is not None:
            return self.explainer.compute_importance_rankings(wearable_df)
        df = load_cleveland_dataset(dataset_path)
        return self.explainer.compute_importance_rankings(df)

    # -----------------------------
    # Tool 10: Clinical Model Validation, Calibration & Data Leakage Audit
    # -----------------------------

    def validate_models(
        self,
        dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
        n_splits: int = 5,
        n_bins: int = 10,
        feature_set: str = "clinical",
        include_engineered_features: bool = True,
        tune_threshold: bool = True,
        include_xgboost: bool = False,
        include_calibration_plot: bool = False,
        calibration_output_path: Optional[Union[str, Path]] = None,
        image_format: str = "png",
    ) -> ModelValidationReport:
        """Run Stratified K-Fold CV (sensitivity, specificity, ROC-AUC, Brier), calibration, and data leakage checks."""
        return run_model_validation_suite(
            dataset_path=dataset_path,
            n_splits=n_splits,
            n_bins=n_bins,
            feature_set=feature_set,
            include_engineered_features=include_engineered_features,
            tune_threshold=tune_threshold,
            include_xgboost=include_xgboost,
            include_calibration_plot=include_calibration_plot,
            calibration_output_path=calibration_output_path,
            image_format=image_format,
        )

    def check_data_leakage(
        self,
        dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
        feature_set: str = "clinical",
        include_engineered_features: bool = True,
    ) -> DataLeakageReport:
        """Run automated data leakage checks on the dataset split and preprocessing pipeline."""
        return run_data_leakage_checks(
            dataset_path=dataset_path,
            feature_set=feature_set,
            include_engineered_features=include_engineered_features,
        )

    def compare_calibrations(
        self,
        dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
        holdout_test_size: float = 0.2,
        outer_splits: int = 5,
        inner_splits: int = 5,
        n_bins: int = 10,
        include_plots: bool = False,
        wearable_plot_path: Optional[Union[str, Path]] = None,
        clinical_plot_path: Optional[Union[str, Path]] = None,
        image_format: str = "png",
    ) -> CalibrationComparisonReport:
        """Compare Uncalibrated, Platt Scaling, and Isotonic Regression via Nested Stratified CV (holdout untouched)."""
        return run_calibration_comparison(
            dataset_path=dataset_path,
            holdout_test_size=holdout_test_size,
            outer_splits=outer_splits,
            inner_splits=inner_splits,
            n_bins=n_bins,
            include_plots=include_plots,
            wearable_plot_path=wearable_plot_path,
            clinical_plot_path=clinical_plot_path,
            image_format=image_format,
        )

    # -----------------------------
    # Tool 11: Downloadable PDF Report Generation (ReportLab)
    # -----------------------------

    def generate_pdf_report(
        self,
        username: Optional[str] = None,
        output_path: Optional[Union[str, Path]] = None,
        title: str = "Cardynex AI — Cardiovascular Intelligence Report",
        assessment: Optional[RiskAssessment] = None,
        wearable_analytics: Optional[WearableAnalyticsReport] = None,
        explanation: Optional[IndividualExplanation] = None,
        global_shap: Optional[GlobalShapReport] = None,
        validation_report: Optional[ModelValidationReport] = None,
        include_user_history: bool = True,
        return_base64: bool = True,
    ) -> PdfReportResult:
        """Generate a professional downloadable PDF report with summaries, charts, SHAP explanations, and limitations."""
        health_report = (
            self.get_health_report(username) if (username and include_user_history) else None
        )
        alert_report = (
            self.get_alert_report(username) if (username and include_user_history) else None
        )
        return generate_cardiovascular_pdf_report(
            title=title,
            patient_id=username,
            assessment=assessment,
            health_report=health_report,
            wearable_analytics=wearable_analytics,
            alert_report=alert_report,
            explanation=explanation,
            global_shap=global_shap,
            validation_report=validation_report,
            output_path=output_path,
            return_base64=return_base64,
        )

    # -----------------------------
    # Tool 12: Direct Data, Risk, Storage, Auth, Calibration Plots & Privacy Utilities
    # -----------------------------

    def build_combined_dataset(
        self,
        dataset_dir: Union[str, Path] = DEFAULT_DATASET_DIR,
        output_path: Union[str, Path] = DEFAULT_COMBINED_DATASET_PATH,
    ) -> Dict[str, Any]:
        """Merge, clean, and deduplicate all available UCI Heart Disease hospital cohorts."""
        df = build_combined_uci_dataset(dataset_dir=dataset_dir, output_path=output_path)
        return {
            "output_path": str(output_path),
            "total_rows": int(len(df)),
            "positive_rate": round(float(df["num"].mean()), 4),
            "columns": list(df.columns),
        }

    def preprocess_heart_dataset(
        self,
        dataset_path: Union[str, Path] = DEFAULT_DATASET_PATH,
        feature_set: str = "wearable",
        include_engineered_features: bool = False,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Dict[str, Any]:
        """Load, split, impute, and scale the heart dataset and return split metadata."""
        ds = preprocess_dataset(
            dataset_path=dataset_path,
            test_size=test_size,
            random_state=random_state,
            feature_set=feature_set,
            include_engineered_features=include_engineered_features,
        )
        return {
            "feature_set": feature_set,
            "include_engineered_features": include_engineered_features,
            "feature_names": ds.feature_names,
            "train_rows": int(len(ds.y_train)),
            "test_rows": int(len(ds.y_test)),
            "train_positive_rate": round(float(ds.y_train.mean()), 4),
            "test_positive_rate": round(float(ds.y_test.mean()), 4),
        }

    def score_wearable_completeness(
        self,
        source: Union[str, Path, io.IOBase, Any],
        input_format: str = "auto",
        is_raw_content: bool = False,
    ) -> DataCompletenessReport:
        """Score cell-level and row-level wearable data completeness without running ML inference."""
        raw_df = load_raw_wearable_data(
            source, input_format=input_format, is_raw_content=is_raw_content
        )
        return compute_data_completeness(raw_df)

    def classify_risk(self, risk_probability: float) -> Dict[str, Any]:
        """Classify a risk probability into risk level, health status, insight, and alert trigger."""
        prob = float(risk_probability)
        alert = evaluate_alert(prob)
        return {
            "risk_probability": round(prob, 4),
            "risk_level": classify_risk_level(prob),
            "health_status": classify_health_status(prob),
            "monitoring_insight": generate_monitoring_insight(prob),
            "alert": alert.to_dict() if alert is not None else None,
        }

    def get_feature_contributions(
        self,
        age: float,
        sex: int,
        blood_pressure: float,
        cholesterol: float,
        heart_rate: float,
        exang: int,
        oldpeak: float,
    ) -> List[FeatureContribution]:
        """Compute sorted per-feature SHAP contributions for a single wearable patient."""
        metrics = PatientMetrics(
            age=age,
            sex=sex,
            blood_pressure=blood_pressure,
            cholesterol=cholesterol,
            heart_rate=heart_rate,
            exang=exang,
            oldpeak=oldpeak,
        )
        return self.explainer.compute_feature_contributions(metrics)

    def render_calibration_plot(
        self,
        validation_report: ModelValidationReport,
        output_path: Optional[Union[str, Path]] = None,
        image_format: str = "png",
        return_base64: bool = True,
    ) -> Dict[str, Any]:
        """Render a headless calibration reliability curve plot from a ModelValidationReport."""
        return _render_calibration_plot(
            [m.calibration for m in validation_report.models],
            output_path=output_path,
            image_format=image_format,
            return_base64=return_base64,
        )

    def save_health_record(
        self,
        username: str,
        heart_rate: float,
        blood_pressure: float,
        cholesterol: float,
        risk_probability: float,
        recommendation: str,
        timestamp: Optional[str] = None,
    ) -> HealthRecord:
        """Persist a health record in the configured repository (in-memory by default)."""
        return self.repository.save_health_record(
            username=username,
            heart_rate=heart_rate,
            blood_pressure=blood_pressure,
            cholesterol=cholesterol,
            risk_probability=risk_probability,
            recommendation=recommendation,
            timestamp=timestamp,
        )

    def get_health_records(self, username: str) -> List[HealthRecord]:
        """Retrieve all stored health records for a user."""
        return self.repository.get_health_records(username)

    def log_health_record_csv(
        self,
        csv_path: Union[str, Path],
        heart_rate: float,
        blood_pressure: float,
        cholesterol: float,
        risk_probability: float,
        recommendation: str,
        timestamp: Optional[str] = None,
    ) -> str:
        """Append a health record to an explicit CSV history file and return its path."""
        return str(
            append_health_record_csv(
                csv_path=csv_path,
                heart_rate=heart_rate,
                blood_pressure=blood_pressure,
                cholesterol=cholesterol,
                risk_probability=risk_probability,
                recommendation=recommendation,
                timestamp=timestamp,
            )
        )

    def create_alert(
        self,
        username: str,
        severity: str,
        message: str,
        timestamp: Optional[str] = None,
    ) -> AlertRecord:
        """Create and store a cardiovascular alert for a user."""
        return self.repository.create_alert(
            username=username,
            severity=severity,
            message=message,
            timestamp=timestamp,
        )

    def register_user(
        self,
        username: str,
        name: str,
        email: str,
        password: str,
    ) -> bool:
        """Register a new user in the configured repository."""
        return self.auth.register_user(
            username=username, name=name, email=email, password=password
        )

    def authenticate_user(self, username: str, password: str) -> bool:
        """Verify user credentials against the configured repository."""
        return self.auth.authenticate_user(username=username, password=password)

    @staticmethod
    def list_quick_questions() -> Dict[str, str]:
        """Return pre-built cardiovascular wellness quick questions for the AI assistant."""
        return dict(QUICK_QUESTIONS)

    @staticmethod
    def redact_sensitive_text(text: str) -> str:
        """Scrub PII, PHI, and credential secrets from free-form text."""
        return redact_text(text)

    @staticmethod
    def sanitize_sensitive_payload(payload: Any) -> Any:
        """Recursively redact sensitive fields in dicts/lists before logging or display."""
        return sanitize_payload(payload)

    # -----------------------------
    # Skill Metadata Discovery & Unified Agent Dispatcher (Agensi)
    # -----------------------------

    @classmethod
    def list_capabilities(cls) -> List[Dict[str, Any]]:
        """Describe every tool capability on CardynexService for Agensi AI agent registration."""
        registry = [
            ("assess_patient", "prediction", "Predict cardiovascular risk probability, health status, clinical recommendation, and alert triggers from 7 wearable vitals (Platt-scaled Wearable Logistic Regression)."),
            ("assess_clinical_patient", "prediction", "Predict cardiovascular risk from all 13 clinical workup features using the Platt-scaled Full Clinical Soft-Voting Ensemble."),
            ("simulate_live_monitoring", "prediction", "Generate bounded, seedable synthetic wearable telemetry with live risk and decision predictions."),
            ("analyze_wearable_csv", "wearable", "Validate, clean, and batch-analyze wearable CSV datasets for cardiovascular risk trends and critical events."),
            ("analyze_wearable_json", "wearable", "Validate, clean, and batch-analyze wearable JSON payloads (file, string, list, or dict) for cardiovascular risk."),
            ("analyze_clinical_batch", "prediction", "Validate all 13 clinical features and run batch Clinical Soft-Voting Ensemble predictions (strictly blocking missing clinical features by default)."),
            ("compute_wearable_analytics", "wearable", "Compute wearable data completeness scores, rolling averages, daily/weekly trends, and statistical anomalies (Z-score & IQR) from CSV or JSON."),
            ("score_wearable_completeness", "wearable", "Score cell-level and row-level wearable data completeness and quality grade without running ML inference."),
            ("classify_risk", "analytics", "Classify a risk probability into risk level, health status, clinical monitoring insight, and alert trigger."),
            ("get_health_report", "reporting", "Compute longitudinal cardiovascular analytics, vital statistics, risk distributions, and trends for a user."),
            ("export_health_report", "reporting", "Export a user's health analytics report as JSON, CSV, or Markdown."),
            ("generate_pdf_report", "reporting", "Generate a professional downloadable PDF report (ReportLab) with analytical summaries, embedded charts, SHAP explanations, and clinical limitations."),
            ("get_alert_report", "alerts", "Summarize cardiovascular risk alerts, severity distribution, timeline, and clinical safety recommendations."),
            ("export_alert_report_csv", "alerts", "Export a user's cardiovascular alert history as CSV."),
            ("create_alert", "alerts", "Create and store a cardiovascular alert for a user."),
            ("save_health_record", "storage", "Persist a health record in the configured repository (in-memory by default)."),
            ("get_health_records", "storage", "Retrieve all stored health records for a user."),
            ("log_health_record_csv", "storage", "Append a health record to an explicit CSV history file."),
            ("register_user", "auth", "Register a new user in the configured repository with salted password hashing."),
            ("authenticate_user", "auth", "Verify user credentials against the configured repository."),
            ("ask_health_assistant", "assistant", "Generate personalized cardiovascular wellness guidance using patient context and an LLM backend (opt-in via allow_external_api=True)."),
            ("list_quick_questions", "assistant", "Return pre-built cardiovascular wellness quick questions for the AI assistant."),
            ("explain_patient", "explainability", "Compute individual SHAP feature contributions, risk/protective drivers, and waterfall plot data (with optional headless PNG/SVG image)."),
            ("get_feature_contributions", "explainability", "Compute sorted per-feature SHAP contributions for a single wearable patient."),
            ("render_waterfall_plot", "explainability", "Render a headless SHAP waterfall plot image (PNG/SVG) from an IndividualExplanation."),
            ("get_shap_importance_rankings", "explainability", "Compute global SHAP feature importance rankings (mean |SHAP|) across a dataset or wearable batch."),
            ("train_and_evaluate", "ml_ops", "Preprocess the combined dataset, train Platt-scaled Wearable LR, Clinical Soft-Voting Ensemble, and Decision RF, and return holdout metrics."),
            ("validate_models", "ml_ops", "Run Stratified K-Fold CV (accuracy, TPR, TNR, ROC-AUC, Brier score), calibration curves, and 6 automated data leakage checks."),
            ("check_data_leakage", "ml_ops", "Run 6 automated data leakage checks on the dataset split and preprocessing pipeline."),
            ("compare_calibrations", "ml_ops", "Compare Uncalibrated, Platt Scaling, and Isotonic Regression via Nested Stratified CV across both modes (holdout untouched)."),
            ("render_calibration_plot", "ml_ops", "Render a headless calibration reliability curve plot from a ModelValidationReport."),
            ("build_combined_dataset", "data", "Merge, clean, and deduplicate all available UCI Heart Disease hospital cohorts into processed.combined.data."),
            ("preprocess_heart_dataset", "data", "Load, split, impute, and scale the heart dataset and return stratified split metadata."),
            ("get_privacy_status", "privacy", "Return active privacy controls (in-memory processing, external API gate, log redaction)."),
            ("redact_sensitive_text", "privacy", "Scrub PII, PHI, and credential secrets from free-form text."),
            ("sanitize_sensitive_payload", "privacy", "Recursively redact sensitive fields in dicts/lists before logging or display."),
        ]
        capabilities: List[Dict[str, Any]] = []
        for name, category, description in registry:
            fn = getattr(cls, name)
            sig = inspect.signature(fn)
            params = [
                p_name
                for p_name in sig.parameters
                if p_name not in ("self", "cls")
            ]
            capabilities.append(
                {
                    "name": name,
                    "category": category,
                    "description": description,
                    "parameters": params,
                }
            )
        return capabilities

    @staticmethod
    def _serialize_result(value: Any) -> Any:
        if hasattr(value, "to_dict") and callable(value.to_dict):
            return value.to_dict()
        if isinstance(value, list):
            return [CardynexService._serialize_result(item) for item in value]
        if isinstance(value, tuple):
            return [CardynexService._serialize_result(item) for item in value]
        if isinstance(value, dict):
            return {k: CardynexService._serialize_result(v) for k, v in value.items()}
        return value

    def invoke_capability(self, capability_name: str, **kwargs: Any) -> Any:
        """Invoke any registered CardynexService capability by name and return JSON-serializable output."""
        valid_names = {c["name"] for c in self.list_capabilities()}
        if capability_name not in valid_names:
            raise ValueError(
                f"Unknown capability '{capability_name}'. "
                f"Available capabilities: {sorted(valid_names)}"
            )
        method = getattr(self, capability_name)
        result = method(**kwargs)
        return self._serialize_result(result)
