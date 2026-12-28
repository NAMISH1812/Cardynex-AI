"""Comprehensive tests for the frontend-independent cardynex_core package."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from cardynex_core import CardynexService, PatientMetrics
from cardynex_core.analytics.alerts import evaluate_alert
from cardynex_core.analytics.risk import (
    classify_health_status,
    classify_risk_level,
    generate_monitoring_insight,
)
from cardynex_core.assistant.engine import HealthAssistantEngine, strip_think_tags
from cardynex_core.data.preprocessing import preprocess_dataset
from cardynex_core.data.wearable import simulate_wearable_readings
from cardynex_core.ml.training import run_training_pipeline
from cardynex_core.storage.auth import UserAuthService
from cardynex_core.storage.repository import HealthRepository, append_health_record_csv


class TestFrontendIndependence(unittest.TestCase):
    def test_no_frontend_modules_loaded(self) -> None:
        import subprocess

        code = (
            "import sys, cardynex_core; "
            "s = cardynex_core.CardynexService(); "
            "s.close(); "
            "forbidden = {'streamlit', 'plotly', 'matplotlib', 'reportlab'}; "
            "loaded = sorted(forbidden.intersection(sys.modules.keys())); "
            "assert not loaded, f'Unexpected frontend modules loaded: {loaded}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Frontend independence check failed: {proc.stderr or proc.stdout}",
        )


class TestDataAndTraining(unittest.TestCase):
    def test_preprocess_cleveland_dataset(self) -> None:
        ds = preprocess_dataset()
        self.assertEqual(len(ds.feature_names), 7)
        self.assertGreater(ds.X_train.shape[0], 200)
        self.assertGreater(ds.X_test.shape[0], 50)
        self.assertEqual(set(ds.y_train.unique()), {0, 1})

    def test_training_and_evaluation_pipeline(self) -> None:
        result = run_training_pipeline(save_artifacts=False, include_xgboost=False)
        self.assertEqual(len(result.evaluations), 3)
        self.assertEqual(len(result.feature_importance), 7)
        self.assertIn("Wearable Logistic Regression", result.roc_curves)
        self.assertIn("Clinical Soft-Voting Ensemble", result.roc_curves)
        self.assertGreater(result.roc_curves["Wearable Logistic Regression"]["auc"], 0.78)
        self.assertGreater(result.roc_curves["Clinical Soft-Voting Ensemble"]["auc"], 0.85)
        # Ensure JSON serializable for agent tool output
        json.dumps(result.to_dict())

    def test_bounded_wearable_simulation(self) -> None:
        r1 = list(simulate_wearable_readings(count=5, interval_seconds=0.0, seed=123))
        r2 = list(simulate_wearable_readings(count=5, interval_seconds=0.0, seed=123))
        self.assertEqual(len(r1), 5)
        self.assertEqual(r1, r2)


class TestRiskAndAlerts(unittest.TestCase):
    def test_classifications(self) -> None:
        self.assertEqual(classify_risk_level(0.9), "High Risk")
        self.assertEqual(classify_risk_level(0.6), "Moderate Risk")
        self.assertEqual(classify_risk_level(0.2), "Low Risk")

        self.assertEqual(classify_health_status(0.85), "Critical")
        self.assertEqual(classify_health_status(0.65), "High")
        self.assertEqual(classify_health_status(0.4), "Moderate")
        self.assertEqual(classify_health_status(0.1), "Stable")

        self.assertIn("stable", generate_monitoring_insight(0.2).lower())

    def test_alert_evaluation(self) -> None:
        self.assertEqual(evaluate_alert(0.90).severity, "Critical")
        self.assertEqual(evaluate_alert(0.70).severity, "High")
        self.assertIsNone(evaluate_alert(0.40))


class TestStorageAndAuth(unittest.TestCase):
    def test_repository_and_auth(self) -> None:
        with HealthRepository(db_path=":memory:") as repo:
            auth = UserAuthService(repo)
            self.assertTrue(auth.register_user("alice", "Alice", "a@example.com", "secret123"))
            self.assertFalse(auth.register_user("alice", "Alice", "a@example.com", "secret123"))
            self.assertTrue(auth.authenticate_user("alice", "secret123"))
            self.assertFalse(auth.authenticate_user("alice", "wrong"))
            self.assertFalse(auth.authenticate_user("missing", "secret123"))

            rec = repo.save_health_record("alice", 120, 140, 240, 0.72, "Seek Medical Attention")
            self.assertIsNotNone(rec.id)
            records = repo.get_health_records("alice")
            self.assertEqual(len(records), 1)

            alert = repo.create_alert("alice", "High", "Elevated cardiovascular risk detected.")
            self.assertIsNotNone(alert.id)
            alerts = repo.get_alerts("alice")
            self.assertEqual(len(alerts), 1)

    def test_csv_history_logger(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "health_history.csv"
            append_health_record_csv(csv_path, 120, 140, 240, 0.5, "Rest Recommended")
            append_health_record_csv(csv_path, 130, 150, 250, 0.7, "Seek Medical Attention")
            content = csv_path.read_text(encoding="utf-8")
            self.assertEqual(len(content.strip().splitlines()), 3)


class TestAssistantEngine(unittest.TestCase):
    def test_strip_think_tags(self) -> None:
        raw = "<think>internal reasoning\nline2</think>\n## Health Assessment\nStay healthy."
        self.assertEqual(strip_think_tags(raw), "## Health Assessment\nStay healthy.")

    def test_missing_config_returns_structured_error(self) -> None:
        engine = HealthAssistantEngine(api_key="", api_url="", allow_external_api=True)
        resp = engine.generate_response("Heart Rate: 100", "Diet tips?")
        self.assertFalse(resp.success)
        self.assertIsNotNone(resp.error)

    @patch("cardynex_core.assistant.engine.requests.post")
    def test_mocked_llm_response(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "<think>chain of thought</think>## Health Assessment\nLooks good."
                    }
                }
            ]
        }
        mock_post.return_value = mock_resp

        engine = HealthAssistantEngine(
            api_key="test-key",
            api_url="https://api.example.com/v1/chat",
            allow_external_api=True,
        )
        resp = engine.generate_response("Heart Rate: 80", "How is my heart?")
        self.assertTrue(resp.success)
        self.assertEqual(resp.reply, "## Health Assessment\nLooks good.")
        json.dumps(resp.to_dict())


class TestCardynexServiceIntegration(unittest.TestCase):
    def test_end_to_end_service_workflow(self) -> None:
        with CardynexService(db_path=":memory:") as service:
            # 1. Single patient assessment + persistence
            assessment = service.assess_patient(
                age=55,
                sex=1,
                blood_pressure=150,
                cholesterol=260,
                heart_rate=145,
                exang=1,
                oldpeak=2.5,
                username="patient_01",
                persist=True,
            )
            self.assertGreaterEqual(assessment.risk_probability, 0.0)
            self.assertLessEqual(assessment.risk_probability, 1.0)
            json.dumps(assessment.to_dict())

            # 1b. Full clinical assessment using Clinical Soft-Voting Ensemble (13 features)
            clinical_assessment = service.assess_clinical_patient(
                age=55,
                sex=1,
                cp=4,
                blood_pressure=150,
                cholesterol=260,
                fbs=0,
                restecg=2,
                heart_rate=145,
                exang=1,
                oldpeak=2.5,
                slope=2,
                ca=1,
                thal=7,
            )
            self.assertGreaterEqual(clinical_assessment.risk_probability, 0.0)
            self.assertLessEqual(clinical_assessment.risk_probability, 1.0)
            json.dumps(clinical_assessment.to_dict())

            # 2. Live monitoring simulation
            live = service.simulate_live_monitoring(count=3, seed=42)
            self.assertEqual(len(live), 3)

            # 3. Batch wearable CSV analysis (with 1 invalid row)
            csv_payload = (
                "age,sex,trestbps,chol,thalach,exang,oldpeak\n"
                "55,1,150,260,145,1,2.5\n"
                "42,0,120,190,165,0,0.2\n"
                "bad,1,130,200,150,0,1.0\n"
            )
            batch = service.analyze_wearable_csv(csv_payload, is_csv_content=True)
            self.assertEqual(batch.summary.total_records, 2)
            self.assertEqual(batch.summary.dropped_rows, 1)
            json.dumps(batch.to_dict())

            # 4. Health reports (JSON, CSV, Markdown)
            report = service.get_health_report("patient_01")
            self.assertEqual(report.total_records, 1)
            self.assertIsNotNone(report.latest_assessment)
            parsed_json = json.loads(service.export_health_report("patient_01", fmt="json"))
            self.assertEqual(parsed_json["username"], "patient_01")
            self.assertIn("heart_rate", service.export_health_report("patient_01", fmt="csv"))
            self.assertIn("# Cardiovascular Health Report", service.export_health_report("patient_01", fmt="markdown"))

            # 5. Alert report
            alert_report = service.get_alert_report("patient_01")
            json.dumps(alert_report.to_dict())
            self.assertIn("severity", service.export_alert_report_csv("patient_01"))

            # 6. Capabilities discovery
            caps = service.list_capabilities()
            self.assertGreaterEqual(len(caps), 36)

    def test_invalid_metrics_raises_value_error(self) -> None:
        bad = PatientMetrics(
            age=-5, sex=1, blood_pressure=120, cholesterol=200, heart_rate=80, exang=0, oldpeak=0.0
        )
        with self.assertRaises(ValueError):
            bad.validate()


class TestShapExplainability(unittest.TestCase):
    def test_individual_explanation_and_feature_contributions(self) -> None:
        with CardynexService(db_path=":memory:") as service:
            exp = service.explain_patient(
                age=55,
                sex=1,
                blood_pressure=150,
                cholesterol=260,
                heart_rate=145,
                exang=1,
                oldpeak=2.5,
                include_waterfall_image=False,
            )
            self.assertEqual(len(exp.contributions), 7)
            self.assertAlmostEqual(exp.shap_sum, exp.predicted_probability, places=2)
            # Contributions sorted by absolute SHAP descending
            abs_vals = [c.abs_shap_value for c in exp.contributions]
            self.assertEqual(abs_vals, sorted(abs_vals, reverse=True))
            # Contribution percentages sum to ~100%
            total_pct = sum(c.contribution_pct for c in exp.contributions)
            self.assertAlmostEqual(total_pct, 100.0, delta=0.5)
            # Waterfall steps connect continuously from base_value to final_value
            self.assertEqual(len(exp.waterfall.steps), 7)
            self.assertAlmostEqual(exp.waterfall.base_value, exp.base_value, places=5)
            self.assertAlmostEqual(exp.waterfall.final_value, exp.shap_sum, places=4)
            for idx in range(len(exp.waterfall.steps) - 1):
                self.assertAlmostEqual(
                    exp.waterfall.steps[idx].cumulative_end,
                    exp.waterfall.steps[idx + 1].cumulative_start,
                    places=5,
                )
            self.assertIsNone(exp.waterfall.image_base64)
            self.assertIn("Predicted cardiovascular risk", exp.summary_text)
            json.dumps(exp.to_dict())

    def test_global_shap_importance_rankings(self) -> None:
        import pandas as pd

        with CardynexService(db_path=":memory:") as service:
            report = service.get_shap_importance_rankings()
            self.assertGreater(report.sample_count, 200)
            self.assertEqual(len(report.importance_rankings), 7)
            mean_abs = [r.mean_abs_shap for r in report.importance_rankings]
            self.assertEqual(mean_abs, sorted(mean_abs, reverse=True))
            self.assertEqual([r.rank for r in report.importance_rankings], list(range(1, 8)))
            self.assertAlmostEqual(
                sum(r.importance_pct for r in report.importance_rankings), 100.0, delta=0.5
            )
            json.dumps(report.to_dict())

            # Also verify custom wearable batch DataFrame
            batch_df = pd.DataFrame(
                [
                    {"age": 55, "sex": 1, "trestbps": 150, "chol": 260, "thalach": 145, "exang": 1, "oldpeak": 2.5},
                    {"age": 42, "sex": 0, "trestbps": 120, "chol": 190, "thalach": 165, "exang": 0, "oldpeak": 0.2},
                ]
            )
            batch_report = service.get_shap_importance_rankings(wearable_df=batch_df)
            self.assertEqual(batch_report.sample_count, 2)
            self.assertEqual(len(batch_report.importance_rankings), 7)

    def test_waterfall_plot_png_and_svg_rendering(self) -> None:
        import base64

        with CardynexService(db_path=":memory:") as service:
            with tempfile.TemporaryDirectory() as tmpdir:
                png_path = Path(tmpdir) / "waterfall.png"
                exp = service.explain_patient(
                    age=62,
                    sex=1,
                    blood_pressure=160,
                    cholesterol=280,
                    heart_rate=125,
                    exang=1,
                    oldpeak=3.0,
                    include_waterfall_image=True,
                    waterfall_output_path=png_path,
                    image_format="png",
                )
                self.assertTrue(png_path.exists())
                self.assertGreater(png_path.stat().st_size, 1000)
                self.assertEqual(exp.waterfall.image_format, "png")
                self.assertIsNotNone(exp.waterfall.image_base64)
                raw_bytes = base64.b64decode(exp.waterfall.image_base64)
                self.assertTrue(raw_bytes.startswith(b"\x89PNG"))

                svg_path = Path(tmpdir) / "waterfall.svg"
                svg_wf = service.render_waterfall_plot(
                    exp, output_path=svg_path, image_format="svg", return_base64=True
                )
                self.assertTrue(svg_path.exists())
                self.assertEqual(svg_wf.image_format, "svg")
                self.assertIn("<svg", svg_path.read_text(encoding="utf-8"))
                json.dumps(svg_wf.to_dict())


class TestWearableAnalytics(unittest.TestCase):
    def _build_multiweek_json_records(self) -> list:
        # 10 readings across 2 ISO weeks with 1 clear statistical outlier (index 8)
        # and 1 incomplete row (index 9) to exercise completeness scoring
        return [
            {"timestamp": "2026-12-14T08:00:00Z", "age": 52, "sex": 1, "blood_pressure": 120, "cholesterol": 200, "heart_rate": 72, "exang": 0, "oldpeak": 0.4},
            {"timestamp": "2026-12-14T20:00:00Z", "age": 52, "sex": 1, "blood_pressure": 122, "cholesterol": 202, "heart_rate": 75, "exang": 0, "oldpeak": 0.4},
            {"timestamp": "2026-12-15T08:00:00Z", "age": 52, "sex": 1, "blood_pressure": 124, "cholesterol": 205, "heart_rate": 76, "exang": 0, "oldpeak": 0.5},
            {"timestamp": "2026-12-16T08:00:00Z", "age": 52, "sex": 1, "blood_pressure": 125, "cholesterol": 206, "heart_rate": 78, "exang": 0, "oldpeak": 0.5},
            {"timestamp": "2026-12-17T08:00:00Z", "age": 52, "sex": 1, "blood_pressure": 126, "cholesterol": 208, "heart_rate": 77, "exang": 0, "oldpeak": 0.6},
            {"timestamp": "2026-12-21T08:00:00Z", "age": 52, "sex": 1, "blood_pressure": 128, "cholesterol": 210, "heart_rate": 80, "exang": 0, "oldpeak": 0.6},
            {"timestamp": "2026-12-22T08:00:00Z", "age": 52, "sex": 1, "blood_pressure": 129, "cholesterol": 212, "heart_rate": 82, "exang": 0, "oldpeak": 0.7},
            {"timestamp": "2026-12-23T08:00:00Z", "age": 52, "sex": 1, "blood_pressure": 130, "cholesterol": 214, "heart_rate": 81, "exang": 0, "oldpeak": 0.7},
            # Statistical anomaly: extreme heart rate and blood pressure spike
            {"timestamp": "2026-12-24T08:00:00Z", "age": 52, "sex": 1, "blood_pressure": 210, "cholesterol": 340, "heart_rate": 195, "exang": 1, "oldpeak": 3.5},
            # Incomplete row (missing cholesterol and invalid heart_rate)
            {"timestamp": "2026-12-25T08:00:00Z", "age": 52, "sex": 1, "blood_pressure": 125, "cholesterol": None, "heart_rate": "bad", "exang": 0, "oldpeak": 0.5},
        ]

    def test_json_input_and_full_wearable_analytics(self) -> None:
        records = self._build_multiweek_json_records()
        json_payload = json.dumps({"records": records})

        with CardynexService(db_path=":memory:") as service:
            # 1. Batch ML analysis from JSON string with aliased vital keys
            batch = service.analyze_wearable_json(json_payload, is_json_content=True)
            self.assertEqual(batch.summary.total_records, 9)
            self.assertEqual(batch.summary.dropped_rows, 1)

            # 2. Full wearable analytics from JSON string
            report = service.compute_wearable_analytics(
                json_payload,
                input_format="json",
                is_raw_content=True,
                rolling_windows=(3, 7),
                z_threshold=2.0,
                iqr_multiplier=1.5,
            )

            # Completeness scores
            self.assertEqual(report.completeness.total_rows, 10)
            self.assertEqual(report.completeness.valid_rows, 9)
            self.assertEqual(report.completeness.incomplete_rows, 1)
            self.assertEqual(report.completeness.missing_counts["chol"], 1)
            self.assertEqual(report.completeness.missing_counts["thalach"], 1)
            self.assertTrue(report.completeness.has_timestamps)
            self.assertEqual(report.completeness.timestamp_completeness, 100.0)
            self.assertEqual(report.completeness.quality_grade, "Excellent")

            # Rolling averages (4 metrics x 2 windows = 8 series)
            self.assertEqual(len(report.rolling_averages), 8)
            for series in report.rolling_averages:
                self.assertEqual(len(series.values), 9)
                self.assertEqual(len(series.timestamps), 9)

            # Daily and weekly trends across 2 weeks
            self.assertEqual(report.timestamp_source, "provided")
            self.assertEqual(len(report.daily_trends), 8)
            self.assertEqual(len(report.weekly_trends), 2)
            self.assertEqual(report.daily_trends[0].record_count, 2)  # 2026-12-14 has 2 readings
            self.assertIn("heart_rate", report.trend_directions)

            # Statistical anomaly detection catches the spike at index 8
            self.assertGreater(report.anomalies.total_anomalies, 0)
            self.assertIn("heart_rate", report.anomalies.anomalies_by_metric)
            self.assertIn("blood_pressure", report.anomalies.anomalies_by_metric)
            hr_anomalies = [a for a in report.anomalies.anomalies if a.metric == "heart_rate"]
            self.assertTrue(any(a.record_index == 8 and a.direction == "high" for a in hr_anomalies))

            # Full JSON serializability for Agensi skill output
            json.dumps(report.to_dict())

    def test_json_file_and_inferred_timestamps_fallback(self) -> None:
        # Payload without timestamps -> inferred daily timestamps
        no_ts_records = [
            {"age": 48, "sex": 0, "trestbps": 118, "chol": 195, "thalach": 150, "exang": 0, "oldpeak": 0.2},
            {"age": 48, "sex": 0, "trestbps": 120, "chol": 198, "thalach": 152, "exang": 0, "oldpeak": 0.3},
            {"age": 48, "sex": 0, "trestbps": 122, "chol": 200, "thalach": 155, "exang": 0, "oldpeak": 0.4},
            {"age": 48, "sex": 0, "trestbps": 124, "chol": 202, "thalach": 156, "exang": 0, "oldpeak": 0.4},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            json_file = Path(tmpdir) / "wearable.json"
            json_file.write_text(json.dumps(no_ts_records), encoding="utf-8")

            with CardynexService(db_path=":memory:") as service:
                report = service.compute_wearable_analytics(json_file)
                self.assertEqual(report.timestamp_source, "inferred")
                self.assertEqual(report.completeness.overall_score, 100.0)
                self.assertFalse(report.completeness.has_timestamps)
                self.assertEqual(len(report.daily_trends), 4)
                self.assertGreaterEqual(len(report.weekly_trends), 1)
                json.dumps(report.to_dict())


class TestModelValidationAndLeakage(unittest.TestCase):
    def test_cross_validation_calibration_and_leakage_checks(self) -> None:
        with CardynexService(db_path=":memory:") as service:
            with tempfile.TemporaryDirectory() as tmpdir:
                cal_png = Path(tmpdir) / "calibration.png"
                report = service.validate_models(
                    n_splits=5,
                    n_bins=10,
                    include_calibration_plot=True,
                    calibration_output_path=cal_png,
                    image_format="png",
                )

                self.assertGreater(report.dataset_rows, 800)
                self.assertEqual(report.n_splits, 5)
                self.assertEqual(report.feature_set, "clinical")
                self.assertEqual(len(report.models), 5)

                best_model = next(m for m in report.models if m.model_name == report.recommended_model)
                self.assertGreaterEqual(best_model.mean_accuracy, 0.79)
                self.assertGreaterEqual(best_model.mean_sensitivity, 0.78)
                self.assertGreaterEqual(best_model.mean_roc_auc, 0.87)
                self.assertLessEqual(best_model.mean_brier_score, 0.15)

                for model_cv in report.models:
                    self.assertEqual(len(model_cv.folds), 5)
                    self.assertGreater(model_cv.mean_sensitivity, 0.70)
                    self.assertGreater(model_cv.mean_specificity, 0.70)
                    self.assertGreater(model_cv.mean_roc_auc, 0.85)
                    self.assertGreaterEqual(model_cv.mean_brier_score, 0.0)
                    self.assertLessEqual(model_cv.mean_brier_score, 0.20)
                    self.assertGreater(len(model_cv.calibration.mean_predicted_value), 0)
                    self.assertGreater(len(model_cv.calibration.fraction_of_positives), 0)
                    self.assertIsNotNone(model_cv.calibration.image_base64)

                self.assertTrue(cal_png.exists())
                self.assertGreater(cal_png.stat().st_size, 1000)

                # Verify all 6 data leakage checks ran and passed
                leakage = report.leakage_report
                self.assertEqual(len(leakage.checks), 6)
                self.assertTrue(leakage.overall_passed)
                self.assertEqual(leakage.checks_failed, 0)

                # Also verify 7-feature wearable mode with engineered features + in-fold threshold tuning
                wearable_report = service.validate_models(
                    n_splits=5,
                    feature_set="wearable",
                    include_engineered_features=True,
                    tune_threshold=True,
                )
                self.assertEqual(wearable_report.feature_set, "wearable")
                self.assertTrue(wearable_report.leakage_report.overall_passed)
                best_wearable = next(
                    m for m in wearable_report.models if m.model_name == wearable_report.recommended_model
                )
                self.assertGreaterEqual(best_wearable.mean_accuracy, 0.76)
                self.assertGreaterEqual(best_wearable.mean_roc_auc, 0.84)
                self.assertGreaterEqual(best_wearable.mean_sensitivity, 0.75)
                self.assertGreaterEqual(best_wearable.mean_specificity, 0.72)

                # JSON serializable for Agensi skill output
                json.dumps(report.to_dict())
                json.dumps(wearable_report.to_dict())


class TestPdfReports(unittest.TestCase):
    def test_generate_comprehensive_downloadable_pdf_report(self) -> None:
        import base64

        with CardynexService(db_path=":memory:") as service:
            # Record 2 checkups so longitudinal trend charts are generated
            a1 = service.assess_patient(
                age=55, sex=1, blood_pressure=140, cholesterol=240, heart_rate=135, exang=0, oldpeak=1.2,
                username="pdf_patient", persist=True,
            )
            a2 = service.assess_patient(
                age=55, sex=1, blood_pressure=160, cholesterol=280, heart_rate=150, exang=1, oldpeak=2.8,
                username="pdf_patient", persist=True,
            )
            explanation = service.explain_patient(
                age=55, sex=1, blood_pressure=160, cholesterol=280, heart_rate=150, exang=1, oldpeak=2.8,
                include_waterfall_image=True,
            )
            wearable_payload = [
                {"timestamp": "2026-12-20T08:00:00Z", "age": 55, "sex": 1, "blood_pressure": 135, "cholesterol": 230, "heart_rate": 130, "exang": 0, "oldpeak": 1.0},
                {"timestamp": "2026-12-21T08:00:00Z", "age": 55, "sex": 1, "blood_pressure": 145, "cholesterol": 250, "heart_rate": 140, "exang": 0, "oldpeak": 1.5},
                {"timestamp": "2026-12-22T08:00:00Z", "age": 55, "sex": 1, "blood_pressure": 160, "cholesterol": 280, "heart_rate": 150, "exang": 1, "oldpeak": 2.8},
            ]
            wearable_analytics = service.compute_wearable_analytics(wearable_payload)

            with tempfile.TemporaryDirectory() as tmpdir:
                pdf_path = Path(tmpdir) / "cardynex_report.pdf"
                pdf_res = service.generate_pdf_report(
                    username="pdf_patient",
                    output_path=pdf_path,
                    assessment=a2,
                    wearable_analytics=wearable_analytics,
                    explanation=explanation,
                    return_base64=True,
                )

                self.assertTrue(pdf_path.exists())
                self.assertGreater(pdf_res.size_bytes, 10_000)
                self.assertEqual(pdf_path.stat().st_size, pdf_res.size_bytes)
                self.assertIsNotNone(pdf_res.pdf_base64)

                raw_pdf = base64.b64decode(pdf_res.pdf_base64)
                self.assertTrue(raw_pdf.startswith(b"%PDF-"))
                self.assertIn("Executive Analytical Summary", pdf_res.sections_included)
                self.assertIn("Visualizations", pdf_res.sections_included)
                self.assertIn("Model Explanations", pdf_res.sections_included)
                self.assertIn("Model Limitations & Clinical Disclaimer", pdf_res.sections_included)

                # JSON serializable for Agensi skill output
                json.dumps(pdf_res.to_dict())


class TestDataPrivacy(unittest.TestCase):
    def test_defaults_to_in_memory_and_external_api_disabled(self) -> None:
        with CardynexService() as service:
            status = service.get_privacy_status()
            self.assertTrue(status["in_memory_only"])
            self.assertFalse(status["allow_external_api"])
            self.assertTrue(status["redact_logs"])
            self.assertTrue(service.repository.is_in_memory)

    @patch("cardynex_core.assistant.engine.requests.post")
    def test_external_api_blocked_by_default(self, mock_post: MagicMock) -> None:
        engine = HealthAssistantEngine(
            api_key="gsk_secret_token_123456",
            api_url="https://api.example.com/v1/chat",
        )
        resp = engine.generate_response("Heart Rate: 145", "Diet tips?")
        self.assertFalse(resp.success)
        self.assertIn("disabled by default", resp.error.lower())
        mock_post.assert_not_called()

    def test_log_redaction_strips_pii_phi_and_secrets(self) -> None:
        import logging
        from cardynex_core.privacy import get_safe_logger, redact_text, sanitize_payload

        captured: list = []

        class _ListHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                captured.append(record.getMessage())

        logger = get_safe_logger("cardynex_core.test_privacy")
        logger.setLevel(logging.INFO)
        handler = _ListHandler()
        logger.addHandler(handler)
        try:
            logger.info(
                "Auth Bearer gsk_supersecretkey999 for jane.doe@hospital.org "
                "password=MySecret123 heart_rate=155 blood_pressure=168 username=jdoe"
            )
            logger.info("Payload: %s", {"password": "abc", "cholesterol": 280, "status": "ok"})
        finally:
            logger.removeHandler(handler)

        self.assertEqual(len(captured), 2)
        first = captured[0]
        self.assertNotIn("gsk_supersecretkey999", first)
        self.assertNotIn("jane.doe@hospital.org", first)
        self.assertNotIn("MySecret123", first)
        self.assertNotIn("155", first)
        self.assertNotIn("168", first)
        self.assertNotIn("jdoe", first)
        self.assertIn("[REDACTED]", first)
        self.assertIn("[REDACTED_EMAIL]", first)

        second = captured[1]
        self.assertNotIn("abc", second)
        self.assertNotIn("280", second)
        self.assertIn("ok", second)

        cleaned = sanitize_payload({"email": "a@b.com", "heart_rate": 140, "model": "lr"})
        self.assertEqual(cleaned["email"], "[REDACTED]")
        self.assertEqual(cleaned["heart_rate"], "[REDACTED]")
        self.assertEqual(cleaned["model"], "lr")
        self.assertNotIn("sk-live123456789", redact_text("token sk-live123456789"))


class TestCalibrationComparison(unittest.TestCase):
    def test_nested_cv_six_configurations_and_holdout_preserved(self) -> None:
        with CardynexService() as service:
            report = service.compare_calibrations(
                holdout_test_size=0.2,
                outer_splits=3,
                inner_splits=3,
                n_bins=10,
                include_plots=True,
            )
            self.assertEqual(report.dev_rows_used + report.holdout_rows_untouched, report.total_dataset_rows)
            self.assertGreater(report.holdout_rows_untouched, 150)
            self.assertEqual(len(report.entries), 6)
            methods_by_mode = {
                mode: {e.calibration_method for e in report.entries if e.mode == mode}
                for mode in ("wearable", "clinical")
            }
            self.assertEqual(methods_by_mode["wearable"], {"uncalibrated", "platt_sigmoid", "isotonic"})
            self.assertEqual(methods_by_mode["clinical"], {"uncalibrated", "platt_sigmoid", "isotonic"})
            self.assertIsNotNone(report.wearable_plot)
            self.assertIsNotNone(report.clinical_plot)
            json.dumps(report.to_dict())


class TestMissingClinicalFeaturePrevention(unittest.TestCase):
    def test_single_patient_wearable_and_clinical_reject_missing_or_nan(self) -> None:
        from cardynex_core import ClinicalPatientMetrics, MissingClinicalFeaturesError

        with CardynexService() as service:
            # Wearable prediction rejects NaN / None / inf
            with self.assertRaises(MissingClinicalFeaturesError) as ctx_w:
                service.assess_patient(
                    age=55, sex=1, blood_pressure=float("nan"), cholesterol=240,
                    heart_rate=140, exang=0, oldpeak=1.2,
                )
            self.assertIn("blood_pressure", ctx_w.exception.missing_features)

            with self.assertRaises(MissingClinicalFeaturesError) as ctx_inf:
                service.assess_patient(
                    age=55, sex=1, blood_pressure=130, cholesterol=float("inf"),
                    heart_rate=140, exang=0, oldpeak=1.2,
                )
            self.assertIn("cholesterol", ctx_inf.exception.missing_features)

            # Clinical prediction rejects missing/NaN clinical-only features (cp, ca, thal)
            with self.assertRaises(MissingClinicalFeaturesError) as ctx_c:
                service.assess_clinical_patient(
                    age=55, sex=1, cp=4, blood_pressure=150, cholesterol=260,
                    fbs=0, restecg=2, heart_rate=145, exang=1, oldpeak=2.5,
                    slope=2, ca=float("nan"), thal=None,  # type: ignore[arg-type]
                )
            self.assertIn("ca", ctx_c.exception.missing_features)
            self.assertIn("thal", ctx_c.exception.missing_features)

            # Dict constructors reject missing keys
            with self.assertRaises(MissingClinicalFeaturesError):
                ClinicalPatientMetrics.from_clinical_dict({"age": 55, "sex": 1, "trestbps": 140})

            # SHAP explanation also blocks NaN features
            with self.assertRaises(MissingClinicalFeaturesError):
                service.explain_patient(
                    age=55, sex=1, blood_pressure=140, cholesterol=240,
                    heart_rate=140, exang=0, oldpeak=float("nan"),
                )

    def test_batch_wearable_and_clinical_prevent_missing_feature_predictions(self) -> None:
        from cardynex_core import MissingClinicalFeaturesError

        with CardynexService() as service:
            # Missing required column in wearable CSV
            bad_csv = "age,sex,trestbps,chol,thalach,exang\n55,1,150,260,145,1\n"
            with self.assertRaises(MissingClinicalFeaturesError) as ctx_col:
                service.analyze_wearable_csv(bad_csv, is_csv_content=True)
            self.assertIn("oldpeak", ctx_col.exception.missing_features)

            # Strict wearable JSON rejects any row with missing value
            incomplete_json = [
                {"age": 55, "sex": 1, "trestbps": 150, "chol": 260, "thalach": 145, "exang": 1, "oldpeak": 2.5},
                {"age": 50, "sex": 0, "trestbps": None, "chol": 210, "thalach": 150, "exang": 0, "oldpeak": 0.5},
            ]
            with self.assertRaises(MissingClinicalFeaturesError) as ctx_strict:
                service.analyze_wearable_json(incomplete_json, strict=True)
            self.assertIn("trestbps", ctx_strict.exception.missing_features)

            # Clinical batch rejects 7-feature wearable data (missing cp, fbs, restecg, slope, ca, thal)
            wearable_only = [
                {"age": 55, "sex": 1, "trestbps": 150, "chol": 260, "thalach": 145, "exang": 1, "oldpeak": 2.5},
            ]
            with self.assertRaises(MissingClinicalFeaturesError) as ctx_cb:
                service.analyze_clinical_batch(wearable_only)
            self.assertIn("cp", ctx_cb.exception.missing_features)
            self.assertIn("thal", ctx_cb.exception.missing_features)

            # Clinical batch rejects NaN value in required clinical column
            clinical_with_nan = [
                {
                    "age": 55, "sex": 1, "cp": 4, "trestbps": 150, "chol": 260,
                    "fbs": 0, "restecg": 2, "thalach": 145, "exang": 1,
                    "oldpeak": 2.5, "slope": 2, "ca": None, "thal": 7,
                }
            ]
            with self.assertRaises(MissingClinicalFeaturesError) as ctx_cnan:
                service.analyze_clinical_batch(clinical_with_nan)
            self.assertIn("ca", ctx_cnan.exception.missing_features)

            # Complete 13-feature clinical batch succeeds
            complete_clinical = [
                {
                    "age": 55, "sex": 1, "cp": 4, "trestbps": 150, "chol": 260,
                    "fbs": 0, "restecg": 2, "thalach": 145, "exang": 1,
                    "oldpeak": 2.5, "slope": 2, "ca": 1, "thal": 7,
                }
            ]
            res = service.analyze_clinical_batch(complete_clinical)
            self.assertEqual(res.summary.total_records, 1)
            self.assertEqual(res.summary.dropped_rows, 0)


if __name__ == "__main__":
    unittest.main()
