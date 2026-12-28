"""High-level CardynexService facade designed for Agensi AI agent skill integration."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from cardynex_core.analytics.alerts import build_alert_report, export_alert_report_csv
from cardynex_core.analytics.pdf_reports import generate_cardiovascular_pdf_report
from cardynex_core.analytics.reporting import (
    build_health_report,
    export_health_report_csv,
    export_health_report_json,
    export_health_report_markdown,
)
from cardynex_core.analytics.wearable import build_wearable_analytics_report
from cardynex_core.assistant.engine import (
    HealthAssistantEngine,
    context_from_assessment,
    context_from_health_record,
)
from cardynex_core.config import (
    DEFAULT_ALLOW_EXTERNAL_API,
    DEFAULT_CLINICAL_MODEL_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_DECISION_MODEL_PATH,
    DEFAULT_HAZARD_MODEL_PATH,
)
from cardynex_core.privacy import PrivacyConfig, configure_privacy_logging
from cardynex_core.data.preprocessing import load_cleveland_dataset
from cardynex_core.data.wearable import (
    load_raw_wearable_data,
    load_wearable_csv,
    load_wearable_json,
)
from cardynex_core.ml.calibration import run_calibration_comparison
from cardynex_core.ml.explainability import ShapExplainer
from cardynex_core.ml.inference import CardiovascularPredictor
from cardynex_core.ml.models import ModelRegistry
from cardynex_core.ml.training import TrainingPipelineResult, run_training_pipeline
from cardynex_core.ml.validation import run_data_leakage_checks, run_model_validation_suite
from cardynex_core.schemas import (
    AlertReport,
    AssistantResponse,
    CalibrationComparisonReport,
    ClinicalPatientMetrics,
    DataLeakageReport,
    GlobalShapReport,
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
from cardynex_core.storage.repository import HealthRepository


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
    # Skill Metadata Discovery (Agensi)
    # -----------------------------

    @staticmethod
    def list_capabilities() -> List[Dict[str, Any]]:
        """Describe the available tool capabilities for Agensi skill registration."""
        return [
            {
                "name": "assess_patient",
                "description": "Predict cardiovascular risk probability, health status, clinical recommendation, and alert triggers from 7 wearable vitals (Wearable Logistic Regression).",
            },
            {
                "name": "assess_clinical_patient",
                "description": "Predict cardiovascular risk from all 13 clinical workup features using the Full Clinical Soft-Voting Ensemble.",
            },
            {
                "name": "simulate_live_monitoring",
                "description": "Generate simulated wearable cardiovascular telemetry with real-time risk and decision predictions.",
            },
            {
                "name": "analyze_wearable_csv",
                "description": "Validate, clean, and batch-analyze wearable CSV datasets for cardiovascular risk trends and critical events.",
            },
            {
                "name": "get_health_report",
                "description": "Compute historical cardiovascular analytics, vital statistics, risk distributions, and exportable JSON/CSV/Markdown reports.",
            },
            {
                "name": "get_alert_report",
                "description": "Summarize cardiovascular risk alerts, severity distribution, timeline, and clinical safety recommendations.",
            },
            {
                "name": "ask_health_assistant",
                "description": "Generate personalized cardiovascular wellness guidance using patient health context and an LLM backend.",
            },
            {
                "name": "train_and_evaluate",
                "description": "Preprocess the Cleveland dataset, train hazard & decision ML models, and compute evaluation metrics, ROC-AUC, and feature importances.",
            },
            {
                "name": "explain_patient",
                "description": "Compute individual SHAP feature contributions, risk/protective drivers, and waterfall plot data (with optional headless PNG/SVG image).",
            },
            {
                "name": "get_shap_importance_rankings",
                "description": "Compute global SHAP feature importance rankings (mean |SHAP|) across the Cleveland dataset or a wearable batch.",
            },
            {
                "name": "analyze_wearable_json",
                "description": "Validate, clean, and batch-analyze wearable JSON payloads (file, JSON string, or list/dict) for cardiovascular risk.",
            },
            {
                "name": "compute_wearable_analytics",
                "description": "Compute wearable data completeness scores, rolling averages, daily/weekly trends, and statistical anomalies (Z-score & IQR) from CSV or JSON.",
            },
            {
                "name": "validate_models",
                "description": "Run Stratified K-Fold cross-validation (sensitivity, specificity, ROC-AUC, Brier score), calibration curves, and automated data leakage checks.",
            },
            {
                "name": "generate_pdf_report",
                "description": "Generate a professional downloadable PDF report (ReportLab) with analytical summaries, embedded visualizations, SHAP model explanations, and clinical limitations.",
            },
        ]
