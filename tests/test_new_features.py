"""Automated test suite for newly added Cardynex Core features.

Preserves tests/test_cardynex_core.py untouched and adds targeted automated
coverage for:
- SHAP explainability edge cases & waterfall rendering
- Wearable analytics (JSON aliases, completeness grades, rolling windows, anomalies)
- Dual-mode Platt-calibrated production models (Wearable LR & Clinical Ensemble)
- Calibration comparison & data leakage checks (wearable + clinical)
- ReportLab PDF reports (in-memory & full multi-section reports)
- Data privacy controls & PII/PHI/secret log redaction
- Missing clinical/wearable feature prevention guards
"""

from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

from cardynex_core import (
    CardynexService,
    ClinicalPatientMetrics,
    MissingClinicalFeaturesError,
    PatientMetrics,
)
from cardynex_core.analytics.pdf_reports import generate_cardiovascular_pdf_report
from cardynex_core.analytics.wearable import (
    compute_data_completeness,
    compute_rolling_averages,
    detect_statistical_anomalies,
)
from cardynex_core.assistant.engine import HealthAssistantEngine
from cardynex_core.data.wearable import load_raw_wearable_json
from cardynex_core.ml.calibration import build_calibrated_estimator, build_wearable_lr_pipeline
from cardynex_core.ml.inference import _assert_complete_numeric_matrix
from cardynex_core.privacy import redact_text, sanitize_payload


class TestPlattCalibratedProductionModels(unittest.TestCase):
    def test_saved_models_are_platt_calibrated_and_functional(self) -> None:
        with CardynexService() as service:
            wearable_model = service.registry.hazard_model
            clinical_model = service.registry.clinical_model

            self.assertIsInstance(wearable_model, CalibratedClassifierCV)
            self.assertEqual(wearable_model.method, "sigmoid")
            self.assertIsInstance(clinical_model, CalibratedClassifierCV)
            self.assertEqual(clinical_model.method, "sigmoid")

            w_res = service.assess_patient(
                age=60, sex=1, blood_pressure=155, cholesterol=270,
                heart_rate=130, exang=1, oldpeak=2.6,
                username="platt_user", persist=True,
            )
            c_res = service.assess_clinical_patient(
                age=60, sex=1, cp=4, blood_pressure=155, cholesterol=270,
                fbs=0, restecg=2, heart_rate=130, exang=1, oldpeak=2.6,
                slope=2, ca=2, thal=7,
                username="platt_user", persist=True,
            )

            self.assertGreaterEqual(w_res.risk_probability, 0.0)
            self.assertLessEqual(w_res.risk_probability, 1.0)
            self.assertGreaterEqual(c_res.risk_probability, 0.0)
            self.assertLessEqual(c_res.risk_probability, 1.0)

            report = service.get_health_report("platt_user")
            self.assertEqual(report.total_records, 2)


class TestShapExplainabilityEdgeCases(unittest.TestCase):
    def test_contributions_direction_and_invalid_inputs(self) -> None:
        with CardynexService() as service:
            metrics = PatientMetrics(
                age=58, sex=1, blood_pressure=150, cholesterol=255,
                heart_rate=138, exang=1, oldpeak=2.0,
            )
            contributions = service.explainer.compute_feature_contributions(metrics)
            self.assertEqual(len(contributions), 7)
            for c in contributions:
                self.assertIn(c.direction, {"increases_risk", "decreases_risk", "neutral"})

            exp = service.explainer.explain_individual(metrics)
            with self.assertRaises(ValueError):
                service.render_waterfall_plot(exp, image_format="bmp")

            with self.assertRaises(ValueError):
                service.explainer.compute_importance_rankings(np.empty((0, 7)))

            with self.assertRaises(ValueError):
                service.explainer.compute_importance_rankings(np.ones((3, 5)))


class TestWearableAnalyticsEdgeCases(unittest.TestCase):
    def test_json_variants_and_column_aliases(self) -> None:
        # Single flat dict with aliases
        single = {
            "age": 50, "sex": 1, "bp": 130, "cholesterol": 210,
            "hr": 145, "exercise_angina": 0, "st_depression": 0.8,
        }
        df_single = load_raw_wearable_json(single)
        self.assertEqual(len(df_single), 1)
        self.assertIn("trestbps", df_single.columns)
        self.assertIn("thalach", df_single.columns)
        self.assertIn("chol", df_single.columns)

        # Wrapped under "readings"
        wrapped = {"readings": [single, single]}
        df_wrapped = load_raw_wearable_json(wrapped)
        self.assertEqual(len(df_wrapped), 2)

        # Invalid JSON array of primitives
        with self.assertRaises(ValueError):
            load_raw_wearable_json("[1, 2, 3]", is_json_content=True)

    def test_completeness_grades_rolling_and_anomaly_edge_cases(self) -> None:
        # Empty DataFrame -> Poor grade, 0.0 score
        empty_comp = compute_data_completeness(pd.DataFrame())
        self.assertEqual(empty_comp.total_rows, 0)
        self.assertEqual(empty_comp.quality_grade, "Poor")

        # Partial completeness with mixed valid/invalid timestamps
        partial_df = pd.DataFrame(
            [
                {"timestamp": "2026-12-20T08:00:00Z", "age": 50, "sex": 1, "trestbps": 120, "chol": 200, "thalach": 140, "exang": 0, "oldpeak": 0.5},
                {"timestamp": "not-a-date", "age": 50, "sex": 1, "trestbps": None, "chol": None, "thalach": 140, "exang": 0, "oldpeak": 0.5},
            ]
        )
        comp = compute_data_completeness(partial_df)
        self.assertEqual(comp.total_rows, 2)
        self.assertEqual(comp.valid_rows, 1)
        self.assertEqual(comp.timestamp_completeness, 50.0)
        self.assertEqual(comp.quality_grade, "Good")

        # Invalid rolling window raises ValueError
        ts = pd.Series(pd.to_datetime(["2026-12-20", "2026-12-21"], utc=True))
        with self.assertRaises(ValueError):
            compute_rolling_averages(partial_df, ts, windows=(0,))

        # Anomaly detection: <3 rows -> 0 anomalies; constant series -> 0 anomalies
        small = detect_statistical_anomalies(partial_df)
        self.assertEqual(small.total_anomalies, 0)

        const_df = pd.DataFrame(
            [{"thalach": 80, "trestbps": 120, "chol": 200, "risk_probability": 0.2}] * 6
        )
        const_anom = detect_statistical_anomalies(const_df)
        self.assertEqual(const_anom.total_anomalies, 0)


class TestCalibrationAndLeakageEdgeCases(unittest.TestCase):
    def test_invalid_calibration_method_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_calibrated_estimator(build_wearable_lr_pipeline(), method="invalid")

    def test_data_leakage_checks_pass_for_both_modes(self) -> None:
        with CardynexService() as service:
            w_leak = service.check_data_leakage(feature_set="wearable")
            c_leak = service.check_data_leakage(feature_set="clinical")
            self.assertTrue(w_leak.overall_passed)
            self.assertEqual(w_leak.checks_failed, 0)
            self.assertTrue(c_leak.overall_passed)
            self.assertEqual(c_leak.checks_failed, 0)


class TestPdfReportVariants(unittest.TestCase):
    def test_in_memory_minimal_pdf_and_fallback_shap_chart(self) -> None:
        with CardynexService() as service:
            assessment = service.assess_patient(
                age=54, sex=0, blood_pressure=128, cholesterol=215,
                heart_rate=155, exang=0, oldpeak=0.6,
            )
            # Explanation WITHOUT pre-rendered waterfall image -> triggers ReportLab fallback SHAP chart
            explanation = service.explain_patient(
                age=54, sex=0, blood_pressure=128, cholesterol=215,
                heart_rate=155, exang=0, oldpeak=0.6,
                include_waterfall_image=False,
            )
            pdf_res = generate_cardiovascular_pdf_report(
                patient_id="anon_subject",
                assessment=assessment,
                explanation=explanation,
                limitations=("Custom limitation 1", "Custom limitation 2"),
                output_path=None,
                return_base64=True,
            )
            self.assertIsNone(pdf_res.file_path)
            self.assertGreater(pdf_res.size_bytes, 5_000)
            raw = base64.b64decode(pdf_res.pdf_base64)
            self.assertTrue(raw.startswith(b"%PDF-"))
            self.assertIn("Model Limitations & Clinical Disclaimer", pdf_res.sections_included)


class TestPrivacyAndMissingFeatureGuards(unittest.TestCase):
    @patch("cardynex_core.assistant.engine.requests.post")
    def test_external_api_error_responses_never_leak_secrets_or_body(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.text = "Internal failure for patient jane@example.com with gsk_secret123456"
        mock_post.return_value = mock_resp

        engine = HealthAssistantEngine(
            api_key="gsk_secret123456",
            api_url="https://api.example.com/v1/chat",
            allow_external_api=True,
        )
        res = engine.generate_response("Heart Rate: 150", "Help")
        self.assertFalse(res.success)
        self.assertNotIn("jane@example.com", res.error)
        self.assertNotIn("gsk_secret123456", res.error)

    def test_nested_payload_redaction(self) -> None:
        nested = {
            "user": {"email": "doc@clinic.org", "password": "pw", "role": "clinician"},
            "readings": [{"heart_rate": 160, "note": "Bearer gsk_abc123456789"}],
        }
        cleaned = sanitize_payload(nested)
        self.assertEqual(cleaned["user"]["email"], "[REDACTED]")
        self.assertEqual(cleaned["user"]["password"], "[REDACTED]")
        self.assertEqual(cleaned["user"]["role"], "clinician")
        self.assertEqual(cleaned["readings"][0]["heart_rate"], "[REDACTED]")
        self.assertNotIn("gsk_abc123456789", cleaned["readings"][0]["note"])
        self.assertIn("[REDACTED_EMAIL]", redact_text("contact a.b@hospital.org"))

    def test_missing_and_invalid_clinical_values_blocked(self) -> None:
        # Boolean or blank string rejected as missing
        with self.assertRaises(MissingClinicalFeaturesError):
            PatientMetrics(
                age=True, sex=1, blood_pressure=130, cholesterol=210,  # type: ignore[arg-type]
                heart_rate=140, exang=0, oldpeak=0.5,
            ).validate()

        with self.assertRaises(MissingClinicalFeaturesError):
            PatientMetrics.from_cleveland_dict(
                {"age": 50, "sex": 1, "trestbps": "", "chol": 200, "thalach": 140, "exang": 0, "oldpeak": 1.0}
            )

        # Out-of-range clinical categoricals rejected
        with self.assertRaises(ValueError):
            ClinicalPatientMetrics(
                age=55, sex=1, cp=9, blood_pressure=140, cholesterol=240,
                fbs=0, restecg=1, heart_rate=140, exang=0, oldpeak=1.0,
                slope=2, ca=0, thal=3,
            ).validate()

        # Defense-in-depth matrix guard
        with self.assertRaises(MissingClinicalFeaturesError):
            _assert_complete_numeric_matrix(
                np.array([[55.0, 1.0, np.nan, 240.0, 140.0, 0.0, 1.0]]),
                ("age", "sex", "trestbps", "chol", "thalach", "exang", "oldpeak"),
                context="unit test",
            )

        # Non-strict clinical batch drops incomplete rows and predicts only complete rows
        mixed_clinical = [
            {
                "age": 55, "sex": 1, "cp": 4, "trestbps": 150, "chol": 260,
                "fbs": 0, "restecg": 2, "thalach": 145, "exang": 1,
                "oldpeak": 2.5, "slope": 2, "ca": 1, "thal": 7,
            },
            {
                "age": 55, "sex": 1, "cp": 4, "trestbps": 150, "chol": 260,
                "fbs": 0, "restecg": 2, "thalach": 145, "exang": 1,
                "oldpeak": 2.5, "slope": 2, "ca": None, "thal": 7,
            },
        ]
        with CardynexService() as service:
            res = service.analyze_clinical_batch(mixed_clinical, strict=False)
            self.assertEqual(res.summary.total_records, 1)
            self.assertEqual(res.summary.dropped_rows, 1)


class TestUnifiedCardynexServiceFacade(unittest.TestCase):
    def test_all_capabilities_discoverable_and_invokable_by_agent(self) -> None:
        with CardynexService() as service:
            caps = service.list_capabilities()
            cap_names = {c["name"] for c in caps}
            self.assertEqual(len(caps), 36)
            for c in caps:
                self.assertIn("category", c)
                self.assertIn("parameters", c)
                self.assertTrue(hasattr(service, c["name"]))

            # Direct agent invocation via invoke_capability returns JSON-serializable output
            privacy = service.invoke_capability("get_privacy_status")
            self.assertTrue(privacy["in_memory_only"])

            risk_info = service.invoke_capability("classify_risk", risk_probability=0.88)
            self.assertEqual(risk_info["risk_level"], "High Risk")
            self.assertEqual(risk_info["alert"]["severity"], "Critical")

            self.assertTrue(
                service.invoke_capability(
                    "register_user",
                    username="agent_u1",
                    name="Agent User",
                    email="u1@example.com",
                    password="pw123",
                )
            )
            self.assertTrue(
                service.invoke_capability(
                    "authenticate_user", username="agent_u1", password="pw123"
                )
            )

            rec = service.invoke_capability(
                "save_health_record",
                username="agent_u1",
                heart_rate=135,
                blood_pressure=142,
                cholesterol=235,
                risk_probability=0.62,
                recommendation="Seek Medical Attention",
            )
            self.assertEqual(rec["username"], "agent_u1")
            recs = service.invoke_capability("get_health_records", username="agent_u1")
            self.assertEqual(len(recs), 1)

            alert = service.invoke_capability(
                "create_alert",
                username="agent_u1",
                severity="High",
                message="Elevated risk",
            )
            self.assertEqual(alert["severity"], "High")

            comp = service.invoke_capability(
                "score_wearable_completeness",
                source=[{"age": 50, "sex": 1, "trestbps": 120, "chol": None, "thalach": 140, "exang": 0, "oldpeak": 0.5}],
            )
            self.assertEqual(comp["total_rows"], 1)
            self.assertEqual(comp["missing_counts"]["chol"], 1)

            contribs = service.invoke_capability(
                "get_feature_contributions",
                age=55, sex=1, blood_pressure=150, cholesterol=260,
                heart_rate=145, exang=1, oldpeak=2.5,
            )
            self.assertEqual(len(contribs), 7)

            prep = service.invoke_capability("preprocess_heart_dataset", feature_set="wearable")
            self.assertGreater(prep["train_rows"], 600)

            quick = service.invoke_capability("list_quick_questions")
            self.assertIn("diet", quick)

            redacted = service.invoke_capability(
                "redact_sensitive_text", text="token Bearer gsk_secret999999"
            )
            self.assertNotIn("gsk_secret999999", redacted)

            with tempfile.TemporaryDirectory() as tmpdir:
                csv_out = service.invoke_capability(
                    "log_health_record_csv",
                    csv_path=Path(tmpdir) / "hist.csv",
                    heart_rate=120,
                    blood_pressure=130,
                    cholesterol=210,
                    risk_probability=0.35,
                    recommendation="Rest Recommended",
                )
                self.assertTrue(Path(csv_out).exists())

            # Unknown capability raises ValueError
            with self.assertRaises(ValueError):
                service.invoke_capability("nonexistent_tool")

            # Verify everything returned above is JSON-serializable
            json.dumps([privacy, risk_info, rec, recs, alert, comp, contribs, prep, quick, redacted])


if __name__ == "__main__":
    unittest.main()
