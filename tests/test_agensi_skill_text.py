"""Strict isolated-script & parity tests for the pure text-only Agensi skill (`agensi_skill_text/`)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cardynex_core import CardynexService
from cardynex_core.config import CLINICAL_FEATURE_COLUMNS, HAZARD_FEATURE_COLUMNS
from cardynex_core.data.preprocessing import preprocess_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
TEXT_SKILL_DIR = REPO_ROOT / "agensi_skill_text"
ZIP_PATH = TEXT_SKILL_DIR / "dist" / "cardynex-agensi-text-skill.zip"


def _run_single_isolated_script(script_src: Path, cli_args: list, stdin_text: str | None = None) -> subprocess.CompletedProcess:
    """Copy ONLY `script_src` into an empty temp dir and execute with `python -I` (isolated stdlib mode)."""
    with tempfile.TemporaryDirectory() as td:
        isolated_script = Path(td) / script_src.name
        shutil.copy2(script_src, isolated_script)
        # Verify literally zero sibling files exist in the temp directory
        assert list(Path(td).iterdir()) == [isolated_script]
        cmd = [sys.executable, "-I", str(isolated_script)] + cli_args
        return subprocess.run(
            cmd,
            cwd=td,
            input=stdin_text,
            capture_output=True,
            text=True,
            check=False,
        )


def _load_isolated_module(script_src: Path, module_name: str):
    """Load a standalone script from an isolated temp copy for fast batch parity verification."""
    td = tempfile.TemporaryDirectory()
    isolated_script = Path(td.name) / script_src.name
    shutil.copy2(script_src, isolated_script)
    spec = importlib.util.spec_from_file_location(module_name, isolated_script)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod, td


class TestTextOnlyAgensiSkill(unittest.TestCase):
    def test_zip_strictly_text_only_and_within_limits(self) -> None:
        self.assertTrue(ZIP_PATH.exists())
        self.assertLess(ZIP_PATH.stat().st_size, 50 * 1024 * 1024)

        total_chars = 0
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            names = zf.namelist()
            self.assertEqual(len(names), 10)
            for name in names:
                self.assertNotIn(".pkl", name)
                self.assertNotIn("decision_random_forest", name)
                text = zf.read(name).decode("utf-8")
                total_chars += len(text)
                for banned in ("Continue Monitoring", "Rest Recommended", "Seek Medical Attention", "Emergency Alert"):
                    self.assertNotIn(banned, text, f"Automated medical recommendation found in {name}")

        self.assertLess(total_chars, 6_000_000)

    def test_each_of_five_scripts_runs_independently_in_isolation(self) -> None:
        s_dir = TEXT_SKILL_DIR / "scripts"
        samples = TEXT_SKILL_DIR / "samples"

        w_sample = (samples / "sample_wearable_patient.json").read_text(encoding="utf-8")
        c_sample = (samples / "sample_clinical_patient.json").read_text(encoding="utf-8")
        b_sample = (samples / "sample_wearable_batch.json").read_text(encoding="utf-8")

        # 1. wearable_predict.py in isolation (python -I, stdin)
        p1 = _run_single_isolated_script(s_dir / "wearable_predict.py", [], stdin_text=w_sample)
        self.assertEqual(p1.returncode, 0, p1.stderr or p1.stdout)
        out1 = json.loads(p1.stdout)
        self.assertTrue(out1["ok"])
        self.assertNotIn("recommendation", out1)

        # Missing feature blocked with exit code 2
        p1_bad = _run_single_isolated_script(s_dir / "wearable_predict.py", ["--input-json", '{"age": 55}'])
        self.assertEqual(p1_bad.returncode, 2)

        # 2. clinical_predict.py in isolation (python -I, stdin)
        p2 = _run_single_isolated_script(s_dir / "clinical_predict.py", [], stdin_text=c_sample)
        self.assertEqual(p2.returncode, 0, p2.stderr or p2.stdout)
        out2 = json.loads(p2.stdout)
        self.assertTrue(out2["ok"])
        self.assertEqual(len(out2["fold_probabilities"]), 5)
        self.assertNotIn("recommendation", out2)

        # 3. wearable_analytics.py in isolation (python -I, stdin)
        p3 = _run_single_isolated_script(s_dir / "wearable_analytics.py", [], stdin_text=b_sample)
        self.assertEqual(p3.returncode, 0, p3.stderr or p3.stdout)
        out3 = json.loads(p3.stdout)
        self.assertTrue(out3["ok"])
        self.assertGreater(out3["result"]["anomalies"]["total_anomalies"], 0)
        self.assertEqual(len(out3["result"]["weekly_trends"]), 2)

        # 4a. shap_explain.py --mode wearable in isolation (python -I)
        p4w = _run_single_isolated_script(
            s_dir / "shap_explain.py", ["--mode", "wearable", "--include-svg"], stdin_text=w_sample
        )
        self.assertEqual(p4w.returncode, 0, p4w.stderr or p4w.stdout)
        out4w = json.loads(p4w.stdout)
        self.assertTrue(out4w["ok"])
        self.assertEqual(len(out4w["result"]["contributions"]), 7)
        self.assertLess(out4w["result"]["additivity_error"], 1e-5)
        self.assertIn("<svg", out4w["result"]["waterfall"]["svg"])

        # Verify wearable SHAP parity vs CardynexService.explain_patient
        w_dict = json.loads(w_sample)
        with CardynexService() as svc:
            ref_exp = svc.explain_patient(**w_dict)
        ref_map = {c.feature: c.shap_value for c in ref_exp.contributions}
        iso_map = {c["feature"]: c["shap_value"] for c in out4w["result"]["contributions"]}
        max_shap_diff = max(abs(ref_map[k] - iso_map[k]) for k in ref_map)
        self.assertLess(max_shap_diff, 1e-5)

        # 4b. shap_explain.py --mode clinical in isolation (python -I)
        p4c = _run_single_isolated_script(
            s_dir / "shap_explain.py",
            ["--mode", "clinical", "--permutations", "8", "--include-svg"],
            stdin_text=c_sample,
        )
        self.assertEqual(p4c.returncode, 0, p4c.stderr or p4c.stdout)
        out4c = json.loads(p4c.stdout)
        self.assertTrue(out4c["ok"])
        self.assertEqual(len(out4c["result"]["contributions"]), 13)
        self.assertLess(out4c["result"]["additivity_error"], 1e-5)
        self.assertIn("<svg", out4c["result"]["waterfall"]["svg"])
        self.assertAlmostEqual(
            out4c["result"]["predicted_probability"], out2["risk_probability"], places=5
        )

        # 5. generate_report.py in isolation (Markdown & HTML with inline SVG)
        report_payload = json.dumps({
            "patient_id": "iso_subject_01",
            "prediction": out2,
            "wearable_analytics": out3["result"],
            "shap_explanation": out4c["result"],
        })
        p5_md = _run_single_isolated_script(
            s_dir / "generate_report.py", ["--format", "markdown"], stdin_text=report_payload
        )
        self.assertEqual(p5_md.returncode, 0, p5_md.stderr or p5_md.stdout)
        out5_md = json.loads(p5_md.stdout)
        self.assertTrue(out5_md["ok"])
        self.assertIn("Model Limitations & Disclaimer", out5_md["content"])

        p5_html = _run_single_isolated_script(
            s_dir / "generate_report.py", ["--format", "html"], stdin_text=report_payload
        )
        self.assertEqual(p5_html.returncode, 0, p5_html.stderr or p5_html.stdout)
        out5_html = json.loads(p5_html.stdout)
        self.assertIn("<svg", out5_html["content"])

    def test_holdout_near_threshold_and_boundary_prediction_parity(self) -> None:
        w_mod, w_td = _load_isolated_module(TEXT_SKILL_DIR / "scripts" / "wearable_predict.py", "iso_w")
        c_mod, c_td = _load_isolated_module(TEXT_SKILL_DIR / "scripts" / "clinical_predict.py", "iso_c")
        try:
            w_mdl = joblib.load(REPO_ROOT / "models" / "wearable_logistic_regression.pkl")
            c_mdl = joblib.load(REPO_ROOT / "models" / "clinical_soft_voting_ensemble.pkl")

            w_ds = preprocess_dataset(feature_set="wearable", random_state=42)
            c_ds = preprocess_dataset(feature_set="clinical", random_state=42)

            # Complete rows from 173-row holdout for Wearable LR (since inference strictly blocks NaN)
            X_w_df = w_ds.X_test_original.dropna().reset_index(drop=True)
            w_ref = w_mdl.predict_proba(X_w_df.to_numpy(dtype=float))[:, 1]
            w_iso = np.array([w_mod.predict_wearable_proba(r)[0] for r in X_w_df.to_numpy(dtype=float)])
            w_diffs = np.abs(w_ref - w_iso)
            self.assertLess(float(w_diffs.max()), 1e-6)
            self.assertTrue(np.array_equal(w_ref >= 0.5, w_iso >= 0.5))

            # Near-threshold wearable samples (closest 5 to 0.50)
            w_near_idx = np.argsort(np.abs(w_ref - 0.5))[:5]
            self.assertTrue(np.array_equal(w_ref[w_near_idx] >= 0.5, w_iso[w_near_idx] >= 0.5))

            # Full 173-row holdout for Clinical Soft-Voting Ensemble (including near-threshold rows)
            X_c_df = c_ds.X_test_original[list(CLINICAL_FEATURE_COLUMNS)].reset_index(drop=True)
            c_ref = c_mdl.predict_proba(X_c_df)[:, 1]
            c_iso = np.array([c_mod.predict_clinical_proba(X_c_df.iloc[i].to_dict())[0] for i in range(len(X_c_df))])
            c_diffs = np.abs(c_ref - c_iso)
            self.assertLess(float(c_diffs.max()), 1e-4)
            self.assertTrue(np.array_equal(c_ref >= 0.5, c_iso >= 0.5))

            c_near_idx = np.argsort(np.abs(c_ref - 0.5))[:5]
            self.assertTrue(np.array_equal(c_ref[c_near_idx] >= 0.5, c_iso[c_near_idx] >= 0.5))

            # Boundary inputs (extreme low & high valid clinical bounds)
            boundary_wearable = [
                {"age": 20, "sex": 0, "trestbps": 80, "chol": 110, "thalach": 200, "exang": 0, "oldpeak": 0.0},
                {"age": 89, "sex": 1, "trestbps": 200, "chol": 420, "thalach": 70, "exang": 1, "oldpeak": 6.0},
            ]
            for row in boundary_wearable:
                vec, _ = w_mod.validate_wearable_record(row)
                p_iso, _ = w_mod.predict_wearable_proba(vec)
                p_ref = float(w_mdl.predict_proba(np.array([vec], dtype=float))[0][1])
                self.assertLess(abs(p_iso - p_ref), 1e-6)
                self.assertEqual(p_iso >= 0.5, p_ref >= 0.5)

            boundary_clinical = [
                {"age": 20, "sex": 0, "cp": 1, "trestbps": 85, "chol": 120, "fbs": 0, "restecg": 0, "thalach": 195, "exang": 0, "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3},
                {"age": 85, "sex": 1, "cp": 4, "trestbps": 200, "chol": 400, "fbs": 1, "restecg": 2, "thalach": 75, "exang": 1, "oldpeak": 5.5, "slope": 3, "ca": 3, "thal": 7},
            ]
            for row in boundary_clinical:
                res_dict = c_mod.validate_clinical_record(row)
                p_iso, _ = c_mod.predict_clinical_proba(res_dict)
                p_ref = float(c_mdl.predict_proba(pd.DataFrame([res_dict]))[0][1])
                self.assertLess(abs(p_iso - p_ref), 1e-4)
                self.assertEqual(p_iso >= 0.5, p_ref >= 0.5)
        finally:
            w_td.cleanup()
            c_td.cleanup()


if __name__ == "__main__":
    unittest.main()
