#!/usr/bin/env python3
"""Unified JSON CLI entry point for the Cardynex Agensi Skill.

Runs strictly against the local `runtime/` bundle (when present) or the
installed `cardynex_core` package, enforcing privacy-first defaults:
- In-memory SQLite processing (`db_path=":memory:"`)
- External API calls disabled (`allow_external_api=False`)
- Automatic PII/PHI/secret log redaction
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

SKILL_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = SKILL_ROOT / "runtime"

# Prefer the self-contained local runtime bundle if staged inside agensi_skill/runtime/
if (RUNTIME_DIR / "cardynex_core").is_dir():
    sys.path.insert(0, str(RUNTIME_DIR))
else:
    # Fallback to repository root during development
    repo_root = SKILL_ROOT.parent
    if (repo_root / "cardynex_core").is_dir():
        sys.path.insert(0, str(repo_root))

from cardynex_core import CardynexService, MissingClinicalFeaturesError  # noqa: E402
from cardynex_core.config import (  # noqa: E402
    DEFAULT_CLINICAL_MODEL_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_DECISION_MODEL_PATH,
    DEFAULT_HAZARD_MODEL_PATH,
)


def _resolve_runtime_paths() -> Dict[str, Path]:
    """Resolve model and dataset paths from local runtime/ bundle when available."""
    runtime_models = RUNTIME_DIR / "models"
    runtime_dataset = RUNTIME_DIR / "dataset" / "processed.combined.data"

    hazard = (
        runtime_models / "wearable_logistic_regression.pkl"
        if (runtime_models / "wearable_logistic_regression.pkl").exists()
        else Path(DEFAULT_HAZARD_MODEL_PATH)
    )
    clinical = (
        runtime_models / "clinical_soft_voting_ensemble.pkl"
        if (runtime_models / "clinical_soft_voting_ensemble.pkl").exists()
        else Path(DEFAULT_CLINICAL_MODEL_PATH)
    )
    decision = (
        runtime_models / "decision_random_forest.pkl"
        if (runtime_models / "decision_random_forest.pkl").exists()
        else Path(DEFAULT_DECISION_MODEL_PATH)
    )
    dataset = runtime_dataset if runtime_dataset.exists() else Path(DEFAULT_DATASET_PATH)
    return {
        "hazard": hazard,
        "clinical": clinical,
        "decision": decision,
        "dataset": dataset,
    }


def _load_json_input(args: argparse.Namespace) -> Any:
    if getattr(args, "input_json", None):
        return json.loads(args.input_json)
    if getattr(args, "input_file", None):
        path = Path(args.input_file)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
    if not sys.stdin.isatty():
        raw = sys.stdin.read().strip()
        if raw:
            return json.loads(raw)
    return None


def _normalize_wearable_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Accept both human-readable vital names and canonical Cleveland names."""
    return {
        "age": payload.get("age"),
        "sex": payload.get("sex"),
        "blood_pressure": payload.get("blood_pressure", payload.get("trestbps")),
        "cholesterol": payload.get("cholesterol", payload.get("chol")),
        "heart_rate": payload.get("heart_rate", payload.get("thalach")),
        "exang": payload.get("exang", payload.get("exercise_angina")),
        "oldpeak": payload.get("oldpeak", payload.get("st_depression")),
    }


def _normalize_clinical_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    base = _normalize_wearable_fields(payload)
    base.update(
        {
            "cp": payload.get("cp"),
            "fbs": payload.get("fbs"),
            "restecg": payload.get("restecg"),
            "slope": payload.get("slope"),
            "ca": payload.get("ca"),
            "thal": payload.get("thal"),
        }
    )
    return base


def _create_service() -> CardynexService:
    paths = _resolve_runtime_paths()
    return CardynexService(
        hazard_model_path=paths["hazard"],
        clinical_model_path=paths["clinical"],
        decision_model_path=paths["decision"],
        db_path=":memory:",
        allow_external_api=False,
    )


def _emit_json(data: Dict[str, Any]) -> None:
    print(json.dumps(data, indent=2))


def run_cli(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cardynex_cli",
        description="Unified JSON CLI for the Cardynex Cardiovascular AI Agensi Skill.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_io_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--input-json", help="Inline JSON payload string.")
        p.add_argument("--input-file", help="Path to a JSON input file.")

    sub.add_parser("capabilities", help="List supported CLI actions and privacy status.")

    p_wp = sub.add_parser("wearable-predict", help="Single-patient wearable risk prediction.")
    _add_io_args(p_wp)

    p_cp = sub.add_parser("clinical-predict", help="Single-patient 13-feature clinical prediction.")
    _add_io_args(p_cp)

    p_cb = sub.add_parser("clinical-batch", help="Batch 13-feature clinical predictions.")
    _add_io_args(p_cb)
    p_cb.add_argument(
        "--non-strict",
        action="store_true",
        help="Drop incomplete rows instead of failing the batch.",
    )

    p_wa = sub.add_parser(
        "wearable-analytics",
        help="Full wearable analytics: completeness, rolling averages, daily/weekly trends, anomalies.",
    )
    _add_io_args(p_wa)

    p_tr = sub.add_parser("trends", help="Focused wearable trend & rolling average analysis.")
    _add_io_args(p_tr)

    p_ex = sub.add_parser("explain", help="Individual SHAP feature contributions & waterfall data.")
    _add_io_args(p_ex)
    p_ex.add_argument("--waterfall-path", help="Optional output path to save waterfall PNG/SVG.")
    p_ex.add_argument("--image-format", default="png", choices=["png", "svg"])
    p_ex.add_argument(
        "--include-waterfall-base64",
        action="store_true",
        help="Include base64-encoded waterfall image in JSON stdout (large payload).",
    )

    p_sr = sub.add_parser("shap-rankings", help="Global SHAP feature importance rankings.")
    _add_io_args(p_sr)

    p_pdf = sub.add_parser("pdf-report", help="Generate downloadable ReportLab PDF report.")
    _add_io_args(p_pdf)
    p_pdf.add_argument("--output-path", help="Optional file path to write the PDF.")
    p_pdf.add_argument(
        "--include-base64",
        action="store_true",
        help="Include base64-encoded PDF bytes in JSON stdout.",
    )

    args = parser.parse_args(argv)
    paths = _resolve_runtime_paths()

    try:
        with _create_service() as service:
            if args.command == "capabilities":
                _emit_json(
                    {
                        "ok": True,
                        "skill": "cardynex-cardiovascular-ai",
                        "privacy": service.get_privacy_status(),
                        "actions": [
                            "capabilities",
                            "wearable-predict",
                            "clinical-predict",
                            "clinical-batch",
                            "wearable-analytics",
                            "trends",
                            "explain",
                            "shap-rankings",
                            "pdf-report",
                        ],
                        "models": {
                            "wearable": paths["hazard"].name,
                            "clinical": paths["clinical"].name,
                            "decision": paths["decision"].name,
                        },
                    }
                )
                return 0

            payload = _load_json_input(args)

            if args.command == "wearable-predict":
                if not isinstance(payload, dict):
                    raise ValueError("wearable-predict requires a JSON object input.")
                fields = _normalize_wearable_fields(payload)
                res = service.assess_patient(**fields)
                _emit_json({"ok": True, "action": args.command, "result": res.to_dict()})
                return 0

            if args.command == "clinical-predict":
                if not isinstance(payload, dict):
                    raise ValueError("clinical-predict requires a JSON object input.")
                fields = _normalize_clinical_fields(payload)
                res = service.assess_clinical_patient(**fields)
                _emit_json({"ok": True, "action": args.command, "result": res.to_dict()})
                return 0

            if args.command == "clinical-batch":
                if payload is None:
                    raise ValueError("clinical-batch requires a JSON array or object with 'records'.")
                res = service.analyze_clinical_batch(
                    payload, input_format="json", strict=not args.non_strict
                )
                _emit_json({"ok": True, "action": args.command, "result": res.to_dict()})
                return 0

            if args.command in ("wearable-analytics", "trends"):
                if payload is None:
                    raise ValueError(f"{args.command} requires a JSON array or object with 'records'.")
                rolling_windows = (3, 7)
                z_threshold = 2.0
                iqr_multiplier = 1.5
                source_data = payload
                if isinstance(payload, dict):
                    rolling_windows = tuple(payload.get("rolling_windows", [3, 7]))
                    z_threshold = float(payload.get("z_threshold", 2.0))
                    iqr_multiplier = float(payload.get("iqr_multiplier", 1.5))
                    if "records" in payload:
                        source_data = payload["records"]
                report = service.compute_wearable_analytics(
                    source_data,
                    input_format="json",
                    rolling_windows=rolling_windows,
                    z_threshold=z_threshold,
                    iqr_multiplier=iqr_multiplier,
                )
                if args.command == "trends":
                    out = {
                        "timestamp_source": report.timestamp_source,
                        "trend_directions": report.trend_directions,
                        "rolling_averages": [r.to_dict() for r in report.rolling_averages],
                        "daily_trends": [d.to_dict() for d in report.daily_trends],
                        "weekly_trends": [w.to_dict() for w in report.weekly_trends],
                    }
                    _emit_json({"ok": True, "action": args.command, "result": out})
                else:
                    _emit_json({"ok": True, "action": args.command, "result": report.to_dict()})
                return 0

            if args.command == "explain":
                if not isinstance(payload, dict):
                    raise ValueError("explain requires a JSON object input.")
                fields = _normalize_wearable_fields(payload)
                exp = service.explain_patient(
                    **fields,
                    include_waterfall_image=bool(args.include_waterfall_base64),
                    waterfall_output_path=args.waterfall_path,
                    image_format=args.image_format,
                )
                _emit_json({"ok": True, "action": args.command, "result": exp.to_dict()})
                return 0

            if args.command == "shap-rankings":
                if payload is not None:
                    from cardynex_core.data.wearable import load_raw_wearable_json

                    wearable_df = load_raw_wearable_json(payload)
                    rankings = service.get_shap_importance_rankings(wearable_df=wearable_df)
                else:
                    rankings = service.get_shap_importance_rankings(dataset_path=paths["dataset"])
                _emit_json({"ok": True, "action": args.command, "result": rankings.to_dict()})
                return 0

            if args.command == "pdf-report":
                if not isinstance(payload, dict):
                    raise ValueError("pdf-report requires a JSON object input.")
                assessment = None
                explanation = None
                wearable_analytics = None

                if "patient" in payload and isinstance(payload["patient"], dict):
                    p_fields = _normalize_wearable_fields(payload["patient"])
                    assessment = service.assess_patient(**p_fields)
                    if payload.get("include_shap", True):
                        explanation = service.explain_patient(
                            **p_fields, include_waterfall_image=False
                        )
                elif "clinical_patient" in payload and isinstance(payload["clinical_patient"], dict):
                    c_fields = _normalize_clinical_fields(payload["clinical_patient"])
                    assessment = service.assess_clinical_patient(**c_fields)

                if "wearable_records" in payload and payload["wearable_records"]:
                    wearable_analytics = service.compute_wearable_analytics(
                        payload["wearable_records"], input_format="json"
                    )

                pdf_res = service.generate_pdf_report(
                    username=payload.get("patient_id"),
                    title=payload.get("title", "Cardynex AI — Cardiovascular Intelligence Report"),
                    assessment=assessment,
                    wearable_analytics=wearable_analytics,
                    explanation=explanation,
                    include_user_history=False,
                    output_path=args.output_path,
                    return_base64=bool(args.include_base64),
                )
                _emit_json({"ok": True, "action": args.command, "result": pdf_res.to_dict()})
                return 0

    except MissingClinicalFeaturesError as exc:
        _emit_json(
            {
                "ok": False,
                "error_type": "MissingClinicalFeaturesError",
                "missing_features": exc.missing_features,
                "message": str(exc),
            }
        )
        return 2
    except Exception as exc:
        _emit_json(
            {
                "ok": False,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
