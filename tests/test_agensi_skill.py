"""Isolated distribution tests for the built Cardynex Agensi Skill ZIP archive."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from cardynex_core import CardynexService

REPO_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = REPO_ROOT / "agensi_skill" / "dist" / "cardynex-agensi-skill.zip"


class TestAgensiSkillDistribution(unittest.TestCase):
    def _run_isolated_cli(self, extracted_root: Path, cli_args: list) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        # Run Python with -I (isolated mode: ignores user site/PYTHONPATH/cwd outside script)
        # Wait: -I excludes venv site-packages; instead strip PYTHONPATH and set cwd=extracted_root
        cmd = [sys.executable, str(extracted_root / "scripts" / "cardynex_cli.py")] + cli_args
        return subprocess.run(
            cmd,
            cwd=str(extracted_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_zip_exclusions_isolated_execution_and_prediction_consistency(self) -> None:
        self.assertTrue(ZIP_PATH.exists(), f"Skill ZIP not found at {ZIP_PATH}")

        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            names = zf.namelist()
            self.assertIn("SKILL.md", names)
            self.assertIn("requirements.txt", names)
            self.assertIn("scripts/cardynex_cli.py", names)
            self.assertIn("runtime/models/wearable_logistic_regression.pkl", names)
            self.assertIn("runtime/models/clinical_soft_voting_ensemble.pkl", names)
            self.assertIn("runtime/models/decision_random_forest.pkl", names)

            # Verify excluded files are strictly absent
            for name in names:
                self.assertNotEqual(Path(name).name, "random_forest.pkl")
                for forbidden in (".venv", ".git", "__pycache__", "auth.py", "training.py", "calibration.py", ".env", "users.db"):
                    self.assertNotIn(forbidden, name)

            with tempfile.TemporaryDirectory() as tmpdir:
                extracted = Path(tmpdir) / "skill_bundle"
                zf.extractall(extracted)

                # 1. Capabilities & privacy defaults
                p_cap = self._run_isolated_cli(extracted, ["capabilities"])
                self.assertEqual(p_cap.returncode, 0, p_cap.stderr or p_cap.stdout)
                cap_data = json.loads(p_cap.stdout)
                self.assertTrue(cap_data["ok"])
                self.assertTrue(cap_data["privacy"]["in_memory_only"])
                self.assertFalse(cap_data["privacy"]["allow_external_api"])

                # 2. Wearable predict + exact consistency check against repo CardynexService
                p_w = self._run_isolated_cli(
                    extracted,
                    ["wearable-predict", "--input-file", "samples/sample_wearable_patient.json"],
                )
                self.assertEqual(p_w.returncode, 0, p_w.stderr or p_w.stdout)
                w_out = json.loads(p_w.stdout)
                self.assertTrue(w_out["ok"])

                # 3. Clinical predict + exact consistency check against repo CardynexService
                p_c = self._run_isolated_cli(
                    extracted,
                    ["clinical-predict", "--input-file", "samples/sample_clinical_patient.json"],
                )
                self.assertEqual(p_c.returncode, 0, p_c.stderr or p_c.stdout)
                c_out = json.loads(p_c.stdout)
                self.assertTrue(c_out["ok"])

                sample_w = json.loads((extracted / "samples" / "sample_wearable_patient.json").read_text(encoding="utf-8"))
                sample_c = json.loads((extracted / "samples" / "sample_clinical_patient.json").read_text(encoding="utf-8"))
                with CardynexService() as repo_service:
                    ref_w = repo_service.assess_patient(**sample_w)
                    ref_c = repo_service.assess_clinical_patient(**sample_c)
                    self.assertEqual(w_out["result"]["risk_probability"], ref_w.risk_probability)
                    self.assertEqual(w_out["result"]["recommendation"], ref_w.recommendation)
                    self.assertEqual(c_out["result"]["risk_probability"], ref_c.risk_probability)
                    self.assertEqual(c_out["result"]["recommendation"], ref_c.recommendation)

                # 4. Wearable analytics & focused trends
                p_wa = self._run_isolated_cli(
                    extracted,
                    ["wearable-analytics", "--input-file", "samples/sample_wearable_batch.json"],
                )
                self.assertEqual(p_wa.returncode, 0, p_wa.stderr or p_wa.stdout)
                wa_out = json.loads(p_wa.stdout)
                self.assertTrue(wa_out["ok"])
                self.assertGreater(wa_out["result"]["anomalies"]["total_anomalies"], 0)

                p_tr = self._run_isolated_cli(
                    extracted,
                    ["trends", "--input-file", "samples/sample_wearable_batch.json"],
                )
                self.assertEqual(p_tr.returncode, 0, p_tr.stderr or p_tr.stdout)
                tr_out = json.loads(p_tr.stdout)
                self.assertTrue(tr_out["ok"])
                self.assertEqual(len(tr_out["result"]["weekly_trends"]), 2)

                # 5. SHAP explain (+ waterfall PNG) & global rankings
                wf_path = Path(tmpdir) / "waterfall.png"
                p_ex = self._run_isolated_cli(
                    extracted,
                    [
                        "explain",
                        "--input-file",
                        "samples/sample_wearable_patient.json",
                        "--waterfall-path",
                        str(wf_path),
                    ],
                )
                self.assertEqual(p_ex.returncode, 0, p_ex.stderr or p_ex.stdout)
                ex_out = json.loads(p_ex.stdout)
                self.assertTrue(ex_out["ok"])
                self.assertEqual(len(ex_out["result"]["contributions"]), 7)
                self.assertTrue(wf_path.exists())
                self.assertGreater(wf_path.stat().st_size, 1000)

                p_sr = self._run_isolated_cli(
                    extracted,
                    ["shap-rankings", "--input-file", "samples/sample_wearable_batch.json"],
                )
                self.assertEqual(p_sr.returncode, 0, p_sr.stderr or p_sr.stdout)
                sr_out = json.loads(p_sr.stdout)
                self.assertTrue(sr_out["ok"])
                self.assertEqual(len(sr_out["result"]["importance_rankings"]), 7)

                # 6. Downloadable ReportLab PDF report
                pdf_path = Path(tmpdir) / "cardynex_skill_report.pdf"
                p_pdf = self._run_isolated_cli(
                    extracted,
                    [
                        "pdf-report",
                        "--input-file",
                        "samples/sample_pdf_request.json",
                        "--output-path",
                        str(pdf_path),
                    ],
                )
                self.assertEqual(p_pdf.returncode, 0, p_pdf.stderr or p_pdf.stdout)
                pdf_out = json.loads(p_pdf.stdout)
                self.assertTrue(pdf_out["ok"])
                self.assertTrue(pdf_path.exists())
                self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF-"))

                # 7. Missing clinical features blocked cleanly with exit code 2
                p_bad = self._run_isolated_cli(
                    extracted,
                    ["wearable-predict", "--input-json", '{"age": 55, "sex": 1}'],
                )
                self.assertEqual(p_bad.returncode, 2)
                bad_out = json.loads(p_bad.stdout)
                self.assertFalse(bad_out["ok"])
                self.assertEqual(bad_out["error_type"], "MissingClinicalFeaturesError")


if __name__ == "__main__":
    unittest.main()
