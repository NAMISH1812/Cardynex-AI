#!/usr/bin/env python3
"""Standalone text-only Report Generator (Markdown / HTML / JSON — stdlib only, no sibling imports).

Consumes JSON outputs from `wearable_predict.py`, `clinical_predict.py`,
`wearable_analytics.py`, and/or `shap_explain.py` and produces a clean,
text-only clinical analytics report with transparent model limitations.
Excludes automated medical action recommendations.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
import sys

CLINICAL_LIMITATIONS = [
    "Research & Decision-Support Only: Outputs are statistical risk probability estimates and do not constitute a medical diagnosis or automated medical action recommendation.",
    "Cohort Generalization: Trained on 862 deduplicated patients from four UCI Heart Disease hospital cohorts (Cleveland, Hungarian, Switzerland, VA Long Beach; 54.76% disease prevalence).",
    "Wearable vs. Clinical Mode: Wearable Logistic Regression uses 7 accessible vitals (holdout ROC-AUC 0.8312, ECE 0.0564); Clinical Soft-Voting Ensemble uses 13 clinical workup features (holdout ROC-AUC 0.9035, ECE 0.0602).",
    "Strict Missing-Feature Policy: Predictions are blocked if any required feature is missing, null, NaN, or out of valid clinical bounds.",
]


def _load_json_input(args):
    if args.input_json:
        return json.loads(args.input_json)
    if args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as fh:
            return json.load(fh)
    if not sys.stdin.isatty():
        raw = sys.stdin.read().strip()
        if raw:
            return json.loads(raw)
    raise ValueError("Provide JSON report payload via --input-json, --input-file, or stdin.")


def render_markdown(payload, generated_at):
    title = payload.get("title", "Cardynex AI — Cardiovascular Analytics Report")
    subject = payload.get("patient_id", "N/A")
    lines = [
        f"# {title}",
        "",
        f"- **Subject ID:** `{subject}`",
        f"- **Generated (UTC):** {generated_at}",
        "",
    ]

    pred = payload.get("prediction")
    if isinstance(pred, dict):
        lines.extend([
            "## 1. Cardiovascular Risk Estimate",
            f"- **Model:** {pred.get('model', 'N/A')}",
            f"- **Calibrated Risk Probability:** `{pred.get('risk_probability', 'N/A')}`",
            f"- **Binary Classification (0.50 cutoff):** `{pred.get('predicted_class', 'N/A')}`",
            "",
        ])

    analytics = payload.get("wearable_analytics")
    if isinstance(analytics, dict):
        comp = analytics.get("completeness", {})
        summ = analytics.get("summary", {})
        anom = analytics.get("anomalies", {})
        lines.extend([
            "## 2. Wearable Telemetry & Trend Summary",
            f"- **Data Completeness:** {comp.get('overall_score', 'N/A')}% ({comp.get('quality_grade', 'N/A')})",
            f"- **Valid Records:** {summ.get('total_records', 0)} (Dropped: {summ.get('dropped_rows', 0)})",
            f"- **Average / Max Risk Probability:** {summ.get('average_risk', 'N/A')} / {summ.get('max_risk', 'N/A')}",
            f"- **Trend Directions:** {json.dumps(analytics.get('trend_directions', {}))}",
            f"- **Statistical Anomalies (Z-score & IQR):** {anom.get('total_anomalies', 0)} across {anom.get('anomalous_record_count', 0)} record(s)",
            "",
        ])

    shap_exp = payload.get("shap_explanation")
    if isinstance(shap_exp, dict):
        lines.extend([
            "## 3. Model Explainability (SHAP)",
            f"- **Mode / Method:** {shap_exp.get('mode', 'N/A')} — {shap_exp.get('shap_method', 'N/A')}",
            f"- **Baseline → Predicted:** `{shap_exp.get('base_value', 'N/A')}` → `{shap_exp.get('predicted_probability', 'N/A')}`",
            "",
            "| Feature | Value | SHAP Impact | Direction | Share (%) |",
            "|---|---:|---:|---|---:|",
        ])
        for c in shap_exp.get("contributions", []):
            lines.append(
                f"| {c.get('display_name', c.get('feature'))} | {c.get('value')} | "
                f"{c.get('shap_value'):+.4f} | {c.get('direction')} | {c.get('contribution_pct')}% |"
            )
        wf_ascii = shap_exp.get("waterfall", {}).get("ascii")
        if wf_ascii:
            lines.extend(["", "```text", wf_ascii, "```", ""])

    lines.append("## 4. Model Limitations & Disclaimer")
    for lim in payload.get("limitations", CLINICAL_LIMITATIONS):
        lines.append(f"- {lim}")
    return "\n".join(lines) + "\n"


def render_html(md_text, payload, generated_at):
    title = html.escape(str(payload.get("title", "Cardynex AI Report")))
    svg = ""
    shap_exp = payload.get("shap_explanation")
    if isinstance(shap_exp, dict):
        svg = shap_exp.get("waterfall", {}).get("svg", "")
    escaped_md = html.escape(md_text)
    return (
        "<!DOCTYPE html>\n<html lang='en'><head><meta charset='utf-8'/>"
        f"<title>{title}</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#0f172a;}"
        "pre{background:#f8fafc;border:1px solid #cbd5e1;padding:14px;border-radius:8px;overflow-x:auto;white-space:pre-wrap;}"
        "</style></head><body>"
        f"<h1>{title}</h1><p><small>Generated: {html.escape(generated_at)}</small></p>"
        f"{svg}<pre>{escaped_md}</pre></body></html>\n"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Standalone text-only Report Generator.")
    parser.add_argument("--input-json", help="Inline JSON report payload.")
    parser.add_argument("--input-file", help="Path to JSON report payload file.")
    parser.add_argument("--format", choices=["markdown", "html", "json"], default="markdown")
    parser.add_argument("--output-path", help="Optional output file path.")
    args = parser.parse_args(argv)
    try:
        payload = _load_json_input(args)
        if not isinstance(payload, dict):
            raise ValueError("Report payload must be a JSON object.")
        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        md_text = render_markdown(payload, generated_at)
        if args.format == "markdown":
            content = md_text
        elif args.format == "html":
            content = render_html(md_text, payload, generated_at)
        else:
            content = json.dumps({
                "generated_at": generated_at,
                "payload": payload,
                "limitations": payload.get("limitations", CLINICAL_LIMITATIONS),
            }, indent=2)

        if args.output_path:
            with open(args.output_path, "w", encoding="utf-8") as fh:
                fh.write(content)

        print(json.dumps({
            "ok": True,
            "action": "generate-report",
            "format": args.format,
            "generated_at": generated_at,
            "size_chars": len(content),
            "output_path": args.output_path,
            "content": content,
        }, indent=2))
        return 0
    except ValueError as exc:
        print(json.dumps({"ok": False, "error_type": "ValidationError", "message": str(exc)}, indent=2))
        return 2
    except Exception as exc:
        print(json.dumps({"ok": False, "error_type": type(exc).__name__, "message": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
